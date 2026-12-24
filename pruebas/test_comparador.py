import json
import os
import unittest

from deteccion.comparador import frontera_pareto, tabla

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestComparador(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(RAIZ, 'ejemplos', 'metricas_sinteticas.json'), encoding='utf-8') as fh:
            self.datos = json.load(fh)

    def test_datos_marcados_como_sinteticos(self):
        self.assertTrue(self.datos['sintetico'])

    def test_pareto(self):
        self.assertEqual(sorted(frontera_pareto(self.datos['modelos'])), ['demo_grande', 'demo_mediano', 'demo_pequeno'])

    def test_empate_no_domina(self):
        filas = [{'modelo': 'a', 'mAP50_95': 0.5, 'latencia_ms': 10}, {'modelo': 'b', 'mAP50_95': 0.5, 'latencia_ms': 10}]
        self.assertEqual(sorted(frontera_pareto(filas)), ['a', 'b'])

    def test_tabla_ordenada(self):
        t = tabla(self.datos['modelos']).splitlines()
        self.assertIn('demo_grande', t[2])
        self.assertIn('demo_pequeno', t[-1])


if __name__ == '__main__':
    unittest.main()
