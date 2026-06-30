# Simulación de una GPU en Software

Simulación funcional de la arquitectura de una GPU implementada en Python, modelando la jerarquía de memoria y el modelo de ejecución de kernels en paralelo.

## Descripción

El proyecto implementa una simulación completa del modelo de ejecución de una GPU: lanzamiento de kernels, gestión de hilos y bloques, y la jerarquía de memoria (registros, memoria compartida, memoria global).

## Componentes

- `gpu.py` — Núcleo principal de la simulación: planificador de kernels y modelo de ejecución paralela
- `kernels.py` — Implementación de kernels de ejemplo ejecutables sobre la GPU simulada
- `nucleo.py` — Modelo del núcleo de procesamiento (SM simplificado)
- `sm.py` — Simulación de un Streaming Multiprocessor (SM) con gestión de warps
- `sm_memory.py` — Gestión de la memoria compartida por SM
- `gpu_memory.py` — Modelo de la memoria global de la GPU

## Tecnologías

- Python 3
