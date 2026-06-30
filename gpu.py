# Copia inicial, se aplicarán cambios de tiling.
from multiprocessing import Queue

from gpu_memory import GPUMemory
from kernels import DIFUMINAR, DIFUMINAR_MATRIZ, ESCALAR, INCR, MULTIPLICAR_MATRICES, SUMAR
from sm import SM


def _recortar_segmento(ini, fin, capacidad, tam_total, block_ini, block_fin):
	"""
	Recorta el segmento [ini, fin) para que quepa en la memoria del SM, 
	intentando mantener el bloque [block_ini, block_fin) dentro del segmento.
	"""
	# Si el segmento ya cabe, no hacer nada.
	if capacidad <= 0:
		return 0, 0

	# Si el bloque ya cabe dentro del segmento, no hacer nada.
	if fin - ini <= capacidad:
		return ini, fin

	# Si el bloque es más grande que la capacidad, recortar el segmento al bloque.
	bloque_len = block_fin - block_ini
	if bloque_len >= capacidad:
		nuevo_ini = max(0, min(block_ini, tam_total - capacidad))
		return nuevo_ini, nuevo_ini + capacidad

	# El bloque cabe pero el segmento no, recortar el segmento alrededor del bloque.
	restante = capacidad - bloque_len
	izq = min(restante // 2, block_ini - ini)
	der = restante - izq

	# Ajustar recorte si se sale del rango total.
	if block_fin + der > fin:
		extra = block_fin + der - fin
		der -= extra
		izq = min(izq + extra, block_ini - ini)

	# Ajustar recorte si se sale del rango total por el otro lado.
	nuevo_ini = block_ini - izq
	nuevo_fin = block_fin + der
	return nuevo_ini, nuevo_fin

def run_kernel(kernel, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm):
	"""
	Ejecuta un kernel en la GPU.
	"""
	
	# El ordenador dice a la GPU lo que debe ejecutar.
	q_bloques = Queue()
	sms = [
		SM(cant_nucleos_por_sm, mem_gpu, tam_mem_sm, q_bloques)
		for _ in range(cant_sms)
	]
	mem_gpu.kernel.value = kernel

	# La GPU divide el trabajo en bloques y los encola.
	indice_bloque = 0
	tam_total = mem_gpu.tam_datos.value
	for block_start in range(0, mem_gpu.tam_datos.value, cant_nucleos_por_sm):
		block_size = min(cant_nucleos_por_sm, mem_gpu.tam_datos.value - block_start)
		block_end = block_start + block_size

		bloque = {
			"indice_bloque": indice_bloque,
			"ini": block_start,
			"tam": block_size,
		}

		# Preparar memoria local para difuminar 1D.
		if kernel == DIFUMINAR:
			radio = mem_gpu.radio_difuminado.value
			ini = max(0, block_start - radio)
			fin = min(tam_total, block_end + radio)
			ini, fin = _recortar_segmento(ini, fin, tam_mem_sm, tam_total, block_start, block_end)
			bloque["radio"] = radio
			bloque["local_ini"] = ini
			bloque["local_dato1"] = list(mem_gpu.dato1[ini:fin])

		# Preparar memoria local para difuminar en matriz.
		elif kernel == DIFUMINAR_MATRIZ:

			# Cargar dimensiones y radio de difuminado para calcular el segmento a cargar.
			columnas = mem_gpu.columnas.value
			radio = mem_gpu.radio_difuminado.value
			fila_ini = block_start // columnas
			fila_fin = (block_end - 1) // columnas
			
			# Calcular el segmento de memoria global a cargar en memoria local, 
			# recortando para que quepa en la memoria del SM y tratando de 
			# mantener el bloque dentro del segmento.
			ini = max(0, (fila_ini - radio) * columnas)
			fin = min(tam_total, (fila_fin + radio + 1) * columnas) # 
			ini, fin = _recortar_segmento(ini, fin, tam_mem_sm, tam_total, block_start, block_end)
			
			# Guardar información del bloque y la memoria local en el bloque de trabajo.
			bloque["radio"] = radio
			bloque["local_ini"] = ini
			bloque["local_dato1"] = list(mem_gpu.dato1[ini:fin])

		# Preparar cache parcial de la fila de A para multiplicacion.
		elif kernel == MULTIPLICAR_MATRICES:

			# Cargar dimensiones de las matrices para calcular el segmento a cargar.
			columnas_a = mem_gpu.columnas_matriz_1.value
			columnas_b = mem_gpu.columnas_matriz_2.value
			fila = block_start // columnas_b
			fila_ini = fila * columnas_a

			# Calcular el segmento de la fila de A a cargar en memoria local, 
			# recortando para que quepa en la memoria del SM y tratando de 
			# mantener el bloque dentro del segmento.
			largo_local = min(columnas_a, tam_mem_sm)
			bloque["fila_a_idx"] = fila
			bloque["fila_a_local"] = list(mem_gpu.dato1[fila_ini:fila_ini + largo_local])

		q_bloques.put(bloque)
		indice_bloque += 1

	for _ in range(cant_sms):
		q_bloques.put(None)

	for s in sms:
		s.start()

	# Espera a que todos los SMs acaben.
	for sm in sms:
		sm.join()

def _aplanar(matriz):
	""" 
	Convierte una matriz a formato plano (lista) y devuelve sus dimensiones.
	"""
	filas = len(matriz)
	columnas = len(matriz[0])
	return filas, columnas, [valor for fila in matriz for valor in fila]

def _reconstruir(datos, filas, columnas):
	"""
	Convierte un vector plano a formato de matriz dada su dimensiones.
	"""
	return [datos[f * columnas:(f + 1) * columnas] for f in range(filas)]

def sumar_matrices(mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm, matriz1, matriz2):
	"""Ejecuta el kernel de suma de matrices.
	
	Transforma el resultado a formato de matriz antes de devolverlo.
	"""
	
	# Transformar las matrices a formato plano y carga en memoria global.
	filas, columnas, datos1 = _aplanar(matriz1)
	_, _, datos2 = _aplanar(matriz2)

	# Cargar dimensiones y datos en memoria global.
	mem_gpu.filas.value = filas
	mem_gpu.columnas.value = columnas
	mem_gpu.tam_datos.value = filas * columnas
	mem_gpu.dato1[:mem_gpu.tam_datos.value] = datos1
	mem_gpu.dato2[:mem_gpu.tam_datos.value] = datos2

	# Ejecutar el kernel.
	run_kernel(SUMAR, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)
	return _reconstruir(list(mem_gpu.res[:mem_gpu.tam_datos.value]), filas, columnas)

def difuminar_matriz(mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm, matriz, radio):
	filas, columnas, datos = _aplanar(matriz)
	"""Ejecuta el kernel de difuminado en matriz.
	
	Transforma el resultado a formato de matriz antes de devolverlo."""

	# Cargar dimensiones y datos en memoria global.
	mem_gpu.filas.value = filas
	mem_gpu.columnas.value = columnas
	mem_gpu.radio_difuminado.value = radio
	mem_gpu.tam_datos.value = filas * columnas
	mem_gpu.dato1[:mem_gpu.tam_datos.value] = datos

	# Ejecutar el kernel.
	run_kernel(DIFUMINAR_MATRIZ, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)
	return _reconstruir(list(mem_gpu.res[:mem_gpu.tam_datos.value]), filas, columnas)

def multiplicar_matrices(mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm, matriz1, matriz2):
	"""Ejecuta el kernel de multiplicacion de matrices.
	
	Transforma el resultado a formato de matriz antes de devolverlo.
	"""

	# Transformar las matrices a formato plano y carga en memoria global.
	filas1, columnas1, datos1 = _aplanar(matriz1)
	_, columnas2, datos2 = _aplanar(matriz2)

	# Cargar dimensiones y datos en memoria global.
	mem_gpu.filas_matriz_1.value = filas1
	mem_gpu.columnas_matriz_1.value = columnas1
	mem_gpu.columnas_matriz_2.value = columnas2
	mem_gpu.tam_datos.value = filas1 * columnas2
	mem_gpu.dato1[:len(datos1)] = datos1
	mem_gpu.dato2[:len(datos2)] = datos2

	# Ejecutar el kernel.
	run_kernel(MULTIPLICAR_MATRICES, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)
	return _reconstruir(list(mem_gpu.res[:mem_gpu.tam_datos.value]), filas1, columnas2)

if __name__ == "__main__":
	cant_sms = 4
	cant_nucleos_por_sm = 5
	tam_mem_gpu = 1000
	tam_mem_sm = 100

	mem_gpu = GPUMemory(tam_mem_gpu)

	# incr ------------------------------------------------------
	mem_gpu.tam_datos.value = 501
	mem_gpu.dato1[:501] = [1.4] * 501

	run_kernel(INCR, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)

	print("incr        :", mem_gpu.res[:10])
	print("rdo esperado: [2.4, 2.4, 2.4, ...]\n")

	# sumar -----------------------------------------------------
	mem_gpu.tam_datos.value = 501
	mem_gpu.dato1[:501] = [5.0] * 501
	mem_gpu.dato2[:501] = [7.0] * 501

	run_kernel(SUMAR, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)

	print("sumar       :", mem_gpu.res[:10])
	print("rdo esperado: [12.0, 12.0, 12.0, ...]\n")

	# difuminar -------------------------------------------------
	mem_gpu.tam_datos.value = 501
	mem_gpu.radio_difuminado.value = 1
	mem_gpu.dato1[:501] = list(range(501))

	run_kernel(DIFUMINAR, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)

	print([i for i in range(10)])
	print("difuminar   :", mem_gpu.res[:10])
	print("rdo esperado: [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, ...]\n")

	# escalar ---------------------------------------------------
	mem_gpu.tam_datos.value = 501
	mem_gpu.dato1[:501] = [8.0] * 501
	mem_gpu.dato2[:501] = [3.0] * 501
	mem_gpu.res[0] = 0.0

	run_kernel(ESCALAR, mem_gpu, cant_sms, cant_nucleos_por_sm, tam_mem_sm)

	print("escalar     :", mem_gpu.res[0])
	print("rdo esperado:", 501 * 24.0)

	# sumar matrices -------------------------------------------
	matriz_a = [[1.0, 2.0], [3.0, 4.0]]
	matriz_b = [[5.0, 6.0], [7.0, 8.0]]

	res_suma_m = sumar_matrices(
		mem_gpu,
		cant_sms,
		cant_nucleos_por_sm,
		tam_mem_sm,
		matriz_a,
		matriz_b,
	)

	print("\nsumar_matriz:", res_suma_m)
	print("rdo esperado:", [[6.0, 8.0], [10.0, 12.0]], "\n")

	# difuminar matriz -----------------------------------------
	matriz_c = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
	res_dif_m = difuminar_matriz(
		mem_gpu,
		cant_sms,
		cant_nucleos_por_sm,
		tam_mem_sm,
		matriz_c,
		radio=1,
	)

	print("difuminar_m :", res_dif_m)
	print("rdo esperado:", [[2.3333333333333335, 2.75, 3.6666666666666665], [4.25, 5.0, 5.75], [6.333333333333333, 7.25, 7.666666666666667]], "\n")

	# multiplicar matrices -------------------------------------
	matriz_d = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
	matriz_e = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
	res_mult_m = multiplicar_matrices(
		mem_gpu,
		cant_sms,
		cant_nucleos_por_sm,
		tam_mem_sm,
		matriz_d,
		matriz_e,
	)

	print("mult_matriz  :", res_mult_m)
	print("rdo esperado:", [[58.0, 64.0], [139.0, 154.0]])
