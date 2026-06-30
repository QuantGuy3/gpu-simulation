from multiprocessing import Process
from nucleo import Nucleo
from gpu_memory import GPUMemory
from multiprocessing import Queue
from sm_memory import SMMemory
from threading import Barrier, Lock

# Un SM consume bloques de trabajo de la cola y lanza sus núcleos.
class SM(Process):
	def __init__(self, cant_nucleos: int, gpu_mem: GPUMemory,
		tam_mem_sm: int, q_bloques: Queue) -> None:
		
		super().__init__()

		# Inicializar atributos del SM.
		self.cant_nucleos = cant_nucleos
		self.gpu_mem = gpu_mem
		self.q_bloques = q_bloques

		self.sm_mem = SMMemory(tam_mem_sm)

	def run(self) -> None:
		""" Ejecuta el SM. 
		
		Procesando bloques de trabajo hasta que la cola indique 
		que no hay más (Centinela).
		Para cada bloque, lanza los núcleos para procesarlo.
		"""

		# La barrera sincroniza los núcleos del SM en cada bloque, 
		# y el lock protege el acceso a la variable de acumulación.
		barrera = Barrier(self.cant_nucleos)
		acc_lock = Lock()

		# Procesar bloques de trabajo hasta que la cola 
		# indique que no hay más (Centinela).
		while (bloque := self.q_bloques.get()) is not None:
			self.sm_mem.cargar_bloque(bloque)

			# Crear los núcleos para este bloque.
			nucleos = [
				Nucleo(i, self.gpu_mem, self.sm_mem, barrera, acc_lock)
				for i in range(self.cant_nucleos)
			]

			# Lanzar los núcleos para procesar el bloque actual.
			for n in nucleos:
				n.start()

			# Esperar a que terminen los núcleos antes de 
			# procesar el siguiente bloque.
			for n in nucleos:
				n.join()
