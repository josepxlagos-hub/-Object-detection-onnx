"""Comparador de modelos a partir de una tabla de metricas (JSON).

Ordena por una metrica de precision, marca la frontera de Pareto precision/latencia y genera una
tabla Markdown. No decide un "ganador": una comparacion valida exige mismos datos, mismo protocolo de
evaluacion y entrenamientos completos (no pruebas de 1-2 epocas).

Uso: python -m deteccion.comparador ejemplos/metricas_sinteticas.json
"""
import json
import sys


def frontera_pareto(filas, maximizar='mAP50_95', minimizar='latencia_ms'):
    """Nombres de los modelos que ningun otro supera a la vez en precision (>=) y latencia (<=),
    siendo estrictamente mejor en al menos una de las dos."""
    out = []
    for a in filas:
        dominado = any(b is not a and b[maximizar] >= a[maximizar] and b[minimizar] <= a[minimizar]
                       and (b[maximizar] > a[maximizar] or b[minimizar] < a[minimizar]) for b in filas)
        if not dominado:
            out.append(a['modelo'])
    return out


def tabla(filas, maximizar='mAP50_95', minimizar='latencia_ms'):
    pareto = set(frontera_pareto(filas, maximizar, minimizar))
    orden = sorted(filas, key=lambda f: (-f[maximizar], f[minimizar]))
    cab = ['#', 'modelo', maximizar, 'mAP50', minimizar, 'Pareto']
    lineas = ['| ' + ' | '.join(cab) + ' |', '|' + '---|' * len(cab)]
    for i, f in enumerate(orden, 1):
        lineas.append('| %d | %s | %.3f | %s | %.1f | %s |' % (
            i, f['modelo'], f[maximizar], '%.3f' % f['mAP50'] if f.get('mAP50') is not None else '-',
            f[minimizar], 'si' if f['modelo'] in pareto else ''))
    return '\n'.join(lineas)


def main(ruta):
    with open(ruta, encoding='utf-8') as fh:
        datos = json.load(fh)
    if datos.get('sintetico'):
        print('AVISO: datos SINTETICOS de demostracion; no son resultados reales.\n')
    print(tabla(datos['modelos']))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'ejemplos/metricas_sinteticas.json')
