# Dependencias de terceros

Este repositorio **no incluye ni copia código de terceros**: solo importa estas bibliotecas, que se instalan aparte con `pip`. Las licencias se comprobaron el 24-12-2026 en los metadatos de las versiones instaladas.

| Biblioteca | Versión probada | Licencia | Uso |
|---|---|---|---|
| numpy | 2.2.6 | BSD-3-Clause (NumPy Developers) | Todo el código |
| onnx | 1.23.2 | Apache-2.0 | Solo en la prueba, para construir un modelo sintético |
| onnxruntime | 1.23.2 | MIT (Microsoft) | Inferencia ONNX |
| Pillow (opcional) | — | MIT-CMU (HPND) | Lectura de imágenes desde la línea de comandos |

Herramienta usada solo para contrastar el evaluador (ni se incluye ni se importa): pycocotools 2.0.11, licencia declarada «FreeBSD» (BSD-2-Clause).
