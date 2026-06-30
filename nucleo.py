from threading import Barrier, Thread

from gpu_memory import GPUMemory
from kernels import KERNELS
from sm_memory import SMMemory


# Hilo que representa un núcleo de cómputo dentro de un SM.
class Nucleo(Thread):
    def __init__(self, core_id: int, gpu_mem: GPUMemory, sm_mem: SMMemory, barrera: Barrier, acc_lock) -> None:
        super().__init__()
        self.core_id = core_id
        self.gpu_mem = gpu_mem
        self.sm_mem = sm_mem
        self.barrera = barrera
        self.acc_lock = acc_lock

    def run(self) -> None:
        # Ejecuta el kernel activo sobre este núcleo.
        KERNELS[self.gpu_mem.kernel.value](self.core_id, self.gpu_mem, self.sm_mem, self.barrera, self.acc_lock)
