import unittest

import numpy as np

from deteccion.evaluacion import average_precision, emparejar, evaluar, iou_matriz


class TestEvaluacion(unittest.TestCase):
    def test_iou(self):
        m = iou_matriz([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
        np.testing.assert_allclose(m[0], [1.0, 50 / 150, 0.0])

    def test_iou_vacio(self):
        self.assertEqual(iou_matriz(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape, (0, 1))

    def test_prediccion_perfecta(self):
        gt = [np.array([[0, 0, 10, 10, 0], [20, 20, 40, 40, 1]], float)]
        pred = [np.array([[0, 0, 10, 10, 0.9, 0], [20, 20, 40, 40, 0.8, 1]], float)]
        r = evaluar(pred, gt, num_clases=2)
        self.assertAlmostEqual(r['mAP50_95'], 1.0)
        self.assertEqual((r['tp'], r['fp'], r['fn']), (2, 0, 0))

    def test_clase_equivocada_no_cuenta(self):
        gt = [np.array([[0, 0, 10, 10, 0]], float)]
        pred = [np.array([[0, 0, 10, 10, 0.9, 1]], float)]
        r = evaluar(pred, gt, num_clases=2)
        self.assertAlmostEqual(r['mAP50_95'], 0.0)
        self.assertIsNone(r['por_clase'][1]['AP50_95'])     # clase sin verdades: fuera del promedio
        self.assertEqual((r['tp'], r['fp'], r['fn']), (0, 1, 1))

    def test_duplicado_es_falso_positivo(self):
        tp, _ = emparejar([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], np.array([[0, 0, 10, 10]], float), 0.5)
        self.assertEqual(tp.tolist(), [True, False])

    def test_ap_fp_por_delante(self):
        # un FP con mas confianza que el unico TP: precision 0.5 en recall 1 -> AP 0.5
        self.assertAlmostEqual(average_precision(np.array([0.0, 1.0]), np.array([0.0, 0.5])), 0.5)

    def test_umbral_iou_afecta_a_ap50_95(self):
        gt = [np.array([[0, 0, 100, 100, 0]], float)]
        pred = [np.array([[0, 0, 100, 80, 0.9, 0]], float)]      # IoU 0.80
        r = evaluar(pred, gt, num_clases=1)
        self.assertAlmostEqual(r['mAP50'], 1.0)
        self.assertAlmostEqual(r['mAP50_95'], 7 / 10)            # aciertos en 0.50..0.80 (7 de 10 umbrales)


if __name__ == '__main__':
    unittest.main()
