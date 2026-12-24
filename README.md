# Evaluación, inferencia ONNX y comparación de detectores de objetos

Ejemplos pequeños y reproducibles para trabajar con detectores de objetos: evaluación de detecciones, inferencia con ONNX Runtime y comparación de modelos. **Todos los datos son sintéticos.** Este repositorio no contiene datasets, pesos ni resultados de proyectos reales, y las cifras que imprimen los ejemplos solo demuestran cómo funciona el código.

## Contenido

| Archivo | Qué hace |
|---|---|
| `deteccion/evaluacion.py` | IoU, emparejamiento voraz por confianza, AP de 101 puntos (estilo COCO) para IoU 0,50:0,95 y 0,50, y P/R/F1 con un umbral de confianza. Solo usa numpy |
| `deteccion/inferencia_onnx.py` | Preprocesado, ejecución con ONNX Runtime, NMS por clase opcional y conversión de las cajas a la imagen original (ver «Preprocesado ONNX») |
| `deteccion/comparador.py` | Ordena modelos a partir de una tabla de métricas y marca la frontera de Pareto entre precisión y latencia |
| `ejemplos/ejemplo_evaluacion.py` | Genera escenas sintéticas, simula un detector imperfecto y lo evalúa |
| `ejemplos/metricas_sinteticas.json` | Métricas **inventadas** (`"sintetico": true`) para probar el comparador |
| `pruebas/` | 14 pruebas con `unittest`. La única que ejecuta un modelo ONNX se omite si faltan `onnx` u `onnxruntime`; las otras 13 solo necesitan numpy |

```bash
pip install -r requirements.txt
python -m unittest discover -s pruebas -t . -v
python ejemplos/ejemplo_evaluacion.py
python -m deteccion.comparador ejemplos/metricas_sinteticas.json
python -m deteccion.inferencia_onnx modelo.onnx imagen.jpg --conf 0.25   # requiere además Pillow y un modelo propio
```

## Evaluación

Formatos de entrada:
- Verdades por imagen: `[M,5]` = `x1, y1, x2, y2, clase`.
- Predicciones por imagen: `[N,6]` = `x1, y1, x2, y2, confianza, clase`.

Diferencias con pycocotools:
- no hay regiones *crowd*;
- no hay métricas por tamaño (S/M/L);
- las clases sin verdades quedan fuera del promedio;
- el límite de detecciones por imagen (`max_det`) es 100 por defecto.

## Preprocesado ONNX (lo que hace exactamente el código)

1. **Entrada:** una imagen `uint8` de forma `[H, W, 3]` en orden **RGB**. Si lees la imagen con OpenCV (que devuelve BGR), conviértela antes.
2. **Letterbox:** se aplica la escala uniforme `min(lado/H, lado/W)`. El nuevo tamaño se redondea al píxel y la imagen se centra en un lienzo cuadrado relleno con el valor 114. El relleno de cada lado es `(lado − tamaño) // 2`.
3. **Redimensionado:** usa **vecino más cercano**, implementado en numpy.
4. **Tensor:** `[1, 3, lado, lado]`, `float32`, con valores entre 0 y 1 (se divide por 255), sin normalizar por media ni desviación.
5. **Salida esperada del modelo:** `[1, N, 6]` = `x1, y1, x2, y2, confianza, clase`, en coordenadas de la entrada del modelo.
6. **Postproceso:**
   - se descartan las detecciones con confianza menor que `conf_min`;
   - opcionalmente se aplica NMS voraz por clase;
   - las cajas se devuelven a la imagen original restando el relleno, dividiendo por la escala y recortándolas a sus bordes.

**Limitaciones:**
- **Calidad del redimensionado:** el vecino más cercano es más tosco que la interpolación bilineal o de área de la mayoría de entrenamientos. Puede cambiar ligeramente las detecciones frente al preprocesado original del modelo.
- **Preprocesado de cada modelo:** el preprocesado tiene que coincidir con el del entrenamiento. Si el modelo espera BGR, valores 0–255, normalización por media o desviación, o un redimensionado sin letterbox, hay que adaptarlo.
- **Tamaño de entrada:** solo admite entradas cuadradas de tamaño fijo, porque toma `lado` de la última dimensión de la entrada. No funciona con ejes dinámicos.
- **Formato de salida:** solo interpreta salidas `[1, N, 6]` con NMS ya hecho o con el NMS opcional. Las salidas crudas (anclas, logits por clase) necesitan un decodificador propio.
- **Precisión de la conversión de cajas:** usa la escala teórica, no la real tras redondear el tamaño, lo que puede dar un error de menos de un píxel.
- **Rendimiento:** solo se ha probado con `CPUExecutionProvider` y un modelo sintético mínimo. No hay medidas de rendimiento.

## Verificaciones

- Se superaron 14 pruebas en un entorno virtual nuevo con Python 3.10.11, numpy 2.2.6, onnx 1.23.2 y onnxruntime 1.23.2.
- Con las semillas 0, 1 y 2 del ejemplo sintético, el mAP50-95 y el mAP50 coincidieron hasta el cuarto decimal con los resultados de pycocotools 2.0.11.
- Se revisó el repositorio con detect-secrets.

Los comandos anteriores permiten repetir las pruebas. El repositorio no incluye un script para la comparación con pycocotools.

## Licencias

Las dependencias y sus licencias están en `LICENCIAS_TERCEROS.md`. Este repositorio no incluye código copiado de terceros. **Aún no tiene licencia propia**: hasta que el autor elija una, se aplican todos los derechos reservados.
