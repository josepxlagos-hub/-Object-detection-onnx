"""Construye en memoria un modelo ONNX minimo (sin pesos de nadie) que devuelve detecciones fijas
en el espacio de entrada del modelo, y comprueba el preprocesado, el filtrado y la vuelta a pixeles."""
import os
import tempfile
import unittest

import numpy as np

from deteccion.inferencia_onnx import DetectorONNX, letterbox, nms_por_clase

try:
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime  # noqa: F401
    HAY_ONNX = True
except ImportError:
    HAY_ONNX = False

LADO = 64
FIJAS = np.array([[[16, 24, 48, 40, 0.90, 1], [0, 0, 8, 8, 0.10, 0]]], np.float32)   # [1, 2, 6]


def modelo_sintetico(ruta):
    const = helper.make_tensor('fijas', TensorProto.FLOAT, FIJAS.shape, FIJAS.flatten().tolist())
    nodos = [helper.make_node('Constant', [], ['c'], value=const),
             helper.make_node('ReduceMax', ['images'], ['m'], keepdims=0),
             helper.make_node('Constant', [], ['cero'], value=helper.make_tensor('z', TensorProto.FLOAT, [], [0.0])),
             helper.make_node('Mul', ['m', 'cero'], ['m0']),
             helper.make_node('Add', ['c', 'm0'], ['detecciones'])]
    g = helper.make_graph(nodos, 'demo',
                          [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, LADO, LADO])],
                          [helper.make_tensor_value_info('detecciones', TensorProto.FLOAT, list(FIJAS.shape))])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, ruta)


class TestPreproceso(unittest.TestCase):
    def test_letterbox_forma_y_relleno(self):
        img = np.full((32, 64, 3), 200, np.uint8)               # apaisada: escala 1, relleno arriba/abajo
        t, escala, pad = letterbox(img, LADO)
        self.assertEqual(t.shape, (1, 3, LADO, LADO))
        self.assertEqual((escala, pad), (1.0, (0, 16)))
        self.assertAlmostEqual(float(t[0, 0, 0, 0]), 114 / 255, places=6)
        self.assertAlmostEqual(float(t[0, 0, 20, 10]), 200 / 255, places=6)

    def test_nms(self):
        det = np.array([[0, 0, 10, 10, 0.9, 0], [1, 1, 10, 10, 0.8, 0], [0, 0, 10, 10, 0.7, 1]], np.float32)
        self.assertEqual(nms_por_clase(det, 0.5)[:, 4].tolist(), [np.float32(0.9), np.float32(0.7)])


@unittest.skipUnless(HAY_ONNX, 'requiere onnx y onnxruntime')
class TestInferencia(unittest.TestCase):
    def test_detecciones_en_pixeles_originales(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = os.path.join(d, 'demo.onnx')
            modelo_sintetico(ruta)
            det = DetectorONNX(ruta)(np.zeros((64, 128, 3), np.uint8), conf_min=0.25)
        # imagen 128x64 -> escala 0.5, relleno vertical 16 px
        self.assertEqual(len(det), 1)                            # la de conf 0.10 se descarta
        np.testing.assert_allclose(det[0, :4], [32, 16, 96, 48])
        self.assertEqual(int(det[0, 5]), 1)


if __name__ == '__main__':
    unittest.main()
