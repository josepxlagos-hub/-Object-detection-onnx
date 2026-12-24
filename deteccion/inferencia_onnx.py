"""Inferencia de un detector exportado a ONNX con ONNX Runtime (CPU por defecto).

Supone un modelo "end-to-end" con:
  entrada  [1, 3, lado, lado], float32, RGB normalizado a 0..1;
  salida   [1, N, 6] = x1, y1, x2, y2, confianza, clase (coordenadas en la imagen de entrada del modelo).
Si el modelo no incluye NMS, `nms_por_clase` lo aplica despues.

El preprocesado es letterbox (escala uniforme + relleno gris 114). El redimensionado usa vecino mas
cercano en numpy para no depender de OpenCV; para produccion conviene interpolacion bilineal y usar
exactamente el mismo preprocesado que en el entrenamiento.
"""
import numpy as np

from deteccion.evaluacion import iou_matriz


def letterbox(img, lado, relleno=114):
    """img [H, W, 3] uint8 RGB -> (tensor [1,3,lado,lado] float32, escala, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    escala = min(lado / h, lado / w)
    nh, nw = max(1, int(round(h * escala))), max(1, int(round(w * escala)))
    filas = np.minimum((np.arange(nh) / escala).astype(int), h - 1)
    cols = np.minimum((np.arange(nw) / escala).astype(int), w - 1)
    lienzo = np.full((lado, lado, 3), relleno, np.uint8)
    py, px = (lado - nh) // 2, (lado - nw) // 2
    lienzo[py:py + nh, px:px + nw] = img[filas][:, cols]
    tensor = lienzo.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor), escala, (px, py)


def deshacer_letterbox(cajas, escala, pad, ancho, alto):
    """Lleva cajas [N,4] del espacio del modelo a pixeles de la imagen original."""
    c = np.asarray(cajas, np.float32).copy()
    c[:, [0, 2]] = (c[:, [0, 2]] - pad[0]) / escala
    c[:, [1, 3]] = (c[:, [1, 3]] - pad[1]) / escala
    c[:, [0, 2]] = c[:, [0, 2]].clip(0, ancho)
    c[:, [1, 3]] = c[:, [1, 3]].clip(0, alto)
    return c


def nms_por_clase(det, umbral_iou=0.5):
    """NMS voraz por clase sobre det [N,6]."""
    det = np.asarray(det, np.float32).reshape(-1, 6)
    quedan = []
    for c in np.unique(det[:, 5]):
        idx = np.where(det[:, 5] == c)[0]
        idx = idx[np.argsort(-det[idx, 4], kind='stable')]
        while len(idx):
            quedan.append(idx[0])
            if len(idx) == 1:
                break
            iou = iou_matriz(det[idx[:1], :4], det[idx[1:], :4])[0]
            idx = idx[1:][iou < umbral_iou]
    quedan = np.array(sorted(quedan, key=lambda i: -det[i, 4]), int)
    return det[quedan] if len(quedan) else det[:0]


class DetectorONNX:
    def __init__(self, ruta_modelo, proveedores=('CPUExecutionProvider',)):
        import onnxruntime as ort
        self.sesion = ort.InferenceSession(str(ruta_modelo), providers=list(proveedores))
        entrada = self.sesion.get_inputs()[0]
        self.nombre_entrada = entrada.name
        self.lado = int(entrada.shape[-1])

    def __call__(self, img_rgb, conf_min=0.25, aplicar_nms=False, umbral_nms=0.5):
        """img_rgb [H,W,3] uint8 -> detecciones [K,6] en pixeles de la imagen original."""
        tensor, escala, pad = letterbox(img_rgb, self.lado)
        salida = np.asarray(self.sesion.run(None, {self.nombre_entrada: tensor})[0])
        det = salida.reshape(-1, 6)
        det = det[det[:, 4] >= conf_min]
        if aplicar_nms:
            det = nms_por_clase(det, umbral_nms)
        det = det.copy()
        det[:, :4] = deshacer_letterbox(det[:, :4], escala, pad, img_rgb.shape[1], img_rgb.shape[0])
        return det


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('imagen', help='requiere Pillow para leer la imagen')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--nms', action='store_true')
    a = ap.parse_args()
    from PIL import Image
    img = np.asarray(Image.open(a.imagen).convert('RGB'))
    for x1, y1, x2, y2, s, c in DetectorONNX(a.modelo)(img, a.conf, a.nms):
        print('clase %d  conf %.3f  caja (%.1f, %.1f, %.1f, %.1f)' % (c, s, x1, y1, x2, y2))


if __name__ == '__main__':
    main()
