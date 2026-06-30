from threading import Barrier

from gpu_memory import GPUMemory
from sm_memory import SMMemory

"""Kernels de la GPU simulada."""

def incr(core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, _: Barrier, __) -> None:
	"""Incrementa un elemento de un vector en 1."""
	if core_id >= sm_mem.tam_bloque:
		return

	idx = sm_mem.ini_bloque + core_id
	gpu_mem.res[idx] = gpu_mem.dato1[idx] + 1.0

def sumar(core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, _: Barrier, __) -> None:
	"""Suma dos elementos de dos vectores."""
	if core_id >= sm_mem.tam_bloque:
		return

	idx = sm_mem.ini_bloque + core_id
	gpu_mem.res[idx] = gpu_mem.dato1[idx] + gpu_mem.dato2[idx]

def difuminar(core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, _: Barrier, __) -> None:
	"""Promedio local 1D de radio configurable
	
	En el caso de los bordes, se recorta la vecindad para que no salga del vector.
	
	Los núcleos de un bloque acceden a memoria local contigua que contiene el 
	segmento del vector que les corresponde, en caso de que no quepa en memoria
	local, acceden a memoria global.
	"""
	if core_id >= sm_mem.tam_bloque:
		return

	# Calcular el índice global del elemento a calcular.
	idx_global = sm_mem.ini_bloque + core_id
	radio = sm_mem.radio

	acumulado = 0.0
	cantidad = 0

	for delta in range(-radio, radio + 1):
		# Verificar que el vecino esté dentro del vector.
		vecino = idx_global + delta
		if not 0 <= vecino < gpu_mem.tam_datos.value:
			continue

		# Calcular la posición del vecino en memoria local.
		vecino_local = vecino - sm_mem.local_ini

		# Acceder a memoria local si el vecino está dentro del segmento local, 
		# sino acceder a memoria global.
		if 0 <= vecino_local < len(sm_mem.local_dato1):
			acumulado += sm_mem.local_dato1[vecino_local]
		else:
			acumulado += gpu_mem.dato1[vecino]

		cantidad += 1

	gpu_mem.res[idx_global] = acumulado / cantidad

def difuminar_matriz(core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, _: Barrier, __) -> None:
	"""Promedio local 2D de radio configurable
	
	En el caso de los bordes, se recorta la vecindad para que no salga de la matriz.
	
	Los núcleos de un bloque acceden a memoria local contigua que contiene el 
	segmento de la matriz que les corresponde, en caso de que no quepa en memoria
	local, acceden a memoria global.
	"""
	if core_id >= sm_mem.tam_bloque:
		return
	idx = sm_mem.ini_bloque + core_id

	# Calcular fila y columna del elemento a calcular.
	filas = gpu_mem.filas.value
	columnas = gpu_mem.columnas.value
	radio = gpu_mem.radio_difuminado.value

	fila = idx // columnas
	columna = idx % columnas

	# Calcular el promedio de la vecindad circular de radio dado.
	radio2 = radio * radio
	acumulado = 0.0
	cantidad = 0

	for delta_fila in range(-radio, radio + 1):

		# Verificar que la fila vecina esté dentro de la matriz.
		vecina_fila = fila + delta_fila
		if not 0 <= vecina_fila < filas:
			continue

		for delta_columna in range(-radio, radio + 1):

			# Verificar que la columna vecina esté dentro de la vecindad circular.
			if delta_fila * delta_fila + delta_columna * delta_columna > radio2:
				continue

			# Verificar que la columna vecina esté dentro de la matriz.
			vecina_columna = columna + delta_columna
			if not 0 <= vecina_columna < columnas:
				continue

			# Calcular el índice del vecino y su posición en memoria local.
			vecino_idx = vecina_fila * columnas + vecina_columna
			vecino_local = vecino_idx - sm_mem.local_ini

			# Acceder a memoria local si el vecino está dentro del segmento local, 
			# sino acceder a memoria global.
			if 0 <= vecino_local < len(sm_mem.local_dato1):
				acumulado += sm_mem.local_dato1[vecino_local]
			else:
				acumulado += gpu_mem.dato1[vecino_idx]

			cantidad += 1

	gpu_mem.res[idx] = acumulado / cantidad

def multiplicar_matrices(core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, _: Barrier, __) -> None:
	"""Implementa la multiplicación de matrices. 
	
	Cada núcleo calcula un elemento de la matriz resultante.
	Se guarda en memoria local la fila de la matriz A que se 
	va a usar para evitar accesos repetidos a memoria global."""
	
	if core_id >= sm_mem.tam_bloque:
		return
	idx = sm_mem.ini_bloque + core_id
	columnas_b = gpu_mem.columnas_matriz_2.value

	# Calcular fila y columna del elemento a calcular.
	fila = idx // columnas_b
	columna = idx % columnas_b
	if fila >= gpu_mem.filas_matriz_1.value:
		return

	# Verificar si la fila de A que se va a usar está en la cache local.
	usar_cache_fila = fila == sm_mem.fila_a_idx and len(sm_mem.fila_a_local) > 0


	# Calcular el producto escalar de la fila de A y 
	# la columna de B.
	columnas_a = gpu_mem.columnas_matriz_1.value 
	acumulado = 0.0
	for k in range(columnas_a):

		# Si la fila de A está en la cache local, usarla, 
		# sino acceder a memoria global.
		if usar_cache_fila and k < len(sm_mem.fila_a_local):
			valor_a = sm_mem.fila_a_local[k]
		else:
			valor_a = gpu_mem.dato1[fila * columnas_a + k]

		# Acceder a memoria global para la columna de B, 
		# ya que no se guarda en cache.
		indice_b = k * columnas_b + columna
		acumulado += valor_a * gpu_mem.dato2[indice_b]

	gpu_mem.res[idx] = acumulado

def escalar(core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, barrera: Barrier, acc_lock) -> None:
	"""Implementa el producto escalar .

	Cada hilo activo calcula su producto y lo suma a un acumulador por bloque
	en memoria local protegido con lock. Finalmente, un hilo por bloque suma 
	el resultado parcial al acumulador global en memoria global.
	"""
	# Inicializar acumulador local a 0.
	if core_id == 0:
		sm_mem.res[0] = 0.0

	# Esperar a que todos los hilos inicialicen el acumulador local.
	barrera.wait()

	# Calcular producto parcial y acumularlo en el acumulador local con lock.
	if core_id < sm_mem.tam_bloque:
		idx = sm_mem.ini_bloque + core_id
		parcial = gpu_mem.dato1[idx] * gpu_mem.dato2[idx]
		with acc_lock:
			sm_mem.res[0] += parcial

	# Esperar a que todos los hilos terminen de acumular en el acumulador local.
	barrera.wait()

	# Un hilo por bloque suma el resultado local al acumulador global con lock.
	if core_id == 0:
		with gpu_mem.res.get_lock():
			gpu_mem.res[0] += sm_mem.res[0]

INCR = 1
SUMAR = 2
DIFUMINAR = 3
DIFUMINAR_MATRIZ = 4
ESCALAR = 5
MULTIPLICAR_MATRICES = 6

KERNELS = {
	INCR: incr,
	SUMAR: sumar,
	DIFUMINAR: difuminar,
	DIFUMINAR_MATRIZ: difuminar_matriz,
	ESCALAR: escalar,
	MULTIPLICAR_MATRICES: multiplicar_matrices,
}
