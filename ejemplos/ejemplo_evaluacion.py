"""Ejemplo con datos SINTETICOS: genera verdades aleatorias, simula un detector imperfecto
(cajas desplazadas, objetos perdidos y falsos positivos) y lo evalua. No usa datos reales."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deteccion.evaluacion import evaluar  # noqa: E402


def escena(rng, n, num_clases, lado=640):
    xy = rng.uniform(0, lado - 120, (n, 2))
    wh = rng.uniform(20, 120, (n, 2))
    return np.column_stack([xy, xy + wh, rng.integers(0, num_clases, n)])


def detector_simulado(rng, gt, p_perdida=0.15, n_fp=2, ruido_px=6.0, lado=640):
    det = []
    for x1, y1, x2, y2, c in gt:
        if rng.random() < p_perdida:
            continue
        caja = np.array([x1, y1, x2, y2]) + rng.normal(0, ruido_px, 4)
        det.append([*caja, rng.uniform(0.5, 0.99), c])
    for x1, y1, x2, y2, c in escena(rng, n_fp, int(gt[:, 4].max()) + 1 if len(gt) else 1, lado):
        det.append([x1, y1, x2, y2, rng.uniform(0.05, 0.6), c])
    return np.array(det).reshape(-1, 6)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    num_clases = 3
    verdades = [escena(rng, int(rng.integers(1, 8)), num_clases) for _ in range(200)]
    predicciones = [detector_simulado(rng, g) for g in verdades]
    r = evaluar(predicciones, verdades, num_clases, umbral_conf=0.40)
    print('DATOS SINTETICOS (demostracion)')
    print('mAP50-95 %.3f | mAP50 %.3f | P %.3f R %.3f F1 %.3f @conf %.2f' % (
        r['mAP50_95'], r['mAP50'], r['precision'], r['recall'], r['f1'], r['umbral_conf']))
    for c, v in r['por_clase'].items():
        print('  clase %d: %d verdades, AP50-95 %.3f, AP50 %.3f' % (c, v['verdades'], v['AP50_95'], v['AP50']))
