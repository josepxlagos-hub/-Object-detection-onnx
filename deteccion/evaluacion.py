"""Evaluacion de detecciones de objetos en numpy puro.

Calcula, por clase y en promedio:
  - AP estilo COCO (interpolacion de 101 puntos de recall) para IoU 0.50:0.95 y 0.50;
  - precision, recall y F1 con un umbral de confianza fijo (IoU 0.50).

Formatos (coordenadas en pixeles, esquinas x1, y1, x2, y2):
  predicciones[i]: array [N, 6] = x1, y1, x2, y2, confianza, clase
  verdades[i]:     array [M, 5] = x1, y1, x2, y2, clase

Simplificaciones frente a pycocotools (documentadas, no ocultas): no hay regiones "crowd" ni
areas S/M/L, y el limite de detecciones por imagen es configurable (max_det, por defecto 100 como COCO).
"""
import numpy as np

UMBRALES_IOU = np.round(np.arange(0.50, 0.951, 0.05), 2)


def iou_matriz(a, b):
    """IoU entre cada caja de a [N,4] y cada caja de b [M,4] -> [N, M]."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def emparejar(cajas_pred, conf_pred, cajas_gt, umbral_iou):
    """Emparejamiento voraz por confianza descendente (como COCO): cada prediccion toma la verdad libre
    con mayor IoU >= umbral. Devuelve (verdaderos_positivos [bool], confianzas), ordenados por confianza."""
    orden = np.argsort(-np.asarray(conf_pred), kind='stable')
    cajas_pred = np.asarray(cajas_pred).reshape(-1, 4)[orden]
    conf = np.asarray(conf_pred)[orden]
    tp = np.zeros(len(orden), bool)
    if len(cajas_gt) and len(cajas_pred):
        m = iou_matriz(cajas_pred, cajas_gt)
        libre = np.ones(len(cajas_gt), bool)
        for i in range(len(cajas_pred)):
            cand = np.where(libre, m[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= umbral_iou:
                tp[i] = True
                libre[j] = False
    return tp, conf


def average_precision(recall, precision):
    """AP con interpolacion COCO de 101 puntos. recall/precision: curvas ordenadas por confianza."""
    if not len(recall):
        return 0.0
    p = np.concatenate([precision, [0.0]])
    for i in range(len(p) - 2, -1, -1):          # envolvente monotona decreciente
        p[i] = max(p[i], p[i + 1])
    puntos = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, puntos, side='left')
    return float(np.mean([p[i] if i < len(recall) else 0.0 for i in idx]))


def _filtrar(pred, max_det):
    pred = np.asarray(pred, np.float64).reshape(-1, 6)
    if len(pred) > max_det:
        pred = pred[np.argsort(-pred[:, 4], kind='stable')[:max_det]]
    return pred


def evaluar(predicciones, verdades, num_clases, umbral_conf=0.25, max_det=100):
    """Devuelve un dict con mAP50_95, mAP50, por_clase y P/R/F1 al umbral_conf (IoU 0.50).
    Las clases sin ninguna verdad se excluyen del promedio (AP = None)."""
    if len(predicciones) != len(verdades):
        raise ValueError('predicciones y verdades deben tener el mismo numero de imagenes')
    preds = [_filtrar(p, max_det) for p in predicciones]
    gts = [np.asarray(g, np.float64).reshape(-1, 5) for g in verdades]
    por_clase = {}
    tp_u = fp_u = fn_u = 0
    for c in range(num_clases):
        n_gt = sum(int((g[:, 4] == c).sum()) for g in gts)
        aps = []
        for umbral in UMBRALES_IOU:
            tps, confs = [], []
            for p, g in zip(preds, gts):
                pc, gc = p[p[:, 5] == c], g[g[:, 4] == c]
                tp, conf = emparejar(pc[:, :4], pc[:, 4], gc[:, :4], umbral)
                tps.append(tp)
                confs.append(conf)
            tp = np.concatenate(tps) if tps else np.zeros(0, bool)
            conf = np.concatenate(confs) if confs else np.zeros(0)
            orden = np.argsort(-conf, kind='stable')
            tp = tp[orden]
            acum_tp = np.cumsum(tp)
            acum_fp = np.cumsum(~tp)
            recall = acum_tp / max(n_gt, 1)
            precision = acum_tp / np.maximum(acum_tp + acum_fp, 1)
            aps.append(average_precision(recall, precision) if n_gt else None)
            if umbral == 0.50:
                sel = conf[orden] >= umbral_conf
                tp_c = int(tp[sel].sum())
                fp_c = int((~tp[sel]).sum())
                tp_u, fp_u, fn_u = tp_u + tp_c, fp_u + fp_c, fn_u + (n_gt - tp_c)
        por_clase[c] = {'verdades': n_gt,
                        'AP50_95': float(np.mean(aps)) if n_gt else None,
                        'AP50': aps[0] if n_gt else None}
    validas = [v for v in por_clase.values() if v['AP50_95'] is not None]
    p = tp_u / max(tp_u + fp_u, 1)
    r = tp_u / max(tp_u + fn_u, 1)
    return {'mAP50_95': float(np.mean([v['AP50_95'] for v in validas])) if validas else None,
            'mAP50': float(np.mean([v['AP50'] for v in validas])) if validas else None,
            'umbral_conf': umbral_conf, 'precision': p, 'recall': r,
            'f1': 2 * p * r / (p + r) if p + r else 0.0,
            'tp': tp_u, 'fp': fp_u, 'fn': fn_u, 'por_clase': por_clase}
