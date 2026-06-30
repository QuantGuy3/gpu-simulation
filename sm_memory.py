# Estoy suponiendo que la memoria de cada SM está estructurada con los campos que me interesan.
# Es poco realista, pero aceptable para esta simulación.

class SMMemory:
	def __init__(self, tam: int) -> None:
		self.capacidad = tam
		self.res = [0.0]
		self.ini_bloque = 0
		self.tam_bloque = 0
		self.indice_bloque = 0

		# Cache local contigua para kernels de difuminado.
		self.local_dato1 = []
		self.local_ini = 0

		# Parametros de difuminado.
		self.radio = 0

		# Cache parcial de fila de A para multiplicacion de matrices.
		self.fila_a_local = []
		self.fila_a_idx = -1

	def cargar_bloque(self, bloque: dict) -> None:
		"""
		Carga la información del bloque a procesar en la memoria del SM.
		Esto incluye parámetros del bloque, datos locales para difuminado,
		y cualquier otra información relevante para el kernel a ejecutar.
		"""

		# Índice del bloque en la secuencia de bloques.
		self.indice_bloque = bloque["indice_bloque"]

		# Índice global del primer elemento del bloque.
		self.ini_bloque = bloque["ini"] 

		# Cantidad de elementos a procesar en el bloque.
		self.tam_bloque = bloque["tam"] # Cantidad de elementos a procesar en el bloque.

		# Índice global del primer elemento en la memoria local.
		self.local_ini = bloque.get("local_ini", 0)
		
		# Datos locales y radio para difuminado, si aplica.
		self.radio = bloque.get("radio", 0)
		self.local_dato1 = bloque.get("local_dato1", [])

		# Parámetros para multiplicación de matrices, si aplica.
		self.fila_a_idx = bloque.get("fila_a_idx", -1)
		self.fila_a_local = bloque.get("fila_a_local", []) 
