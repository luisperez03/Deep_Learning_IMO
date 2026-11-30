"""Evaluación ÚNICA en test de los 10 rivales de la familia confirmatoria (protocolo E3 §5 y §9).

Corre donde están los checkpoints de la campaña (Colab con la carpeta de Drive). Es el mismo arnés que
evaluar_campana.py (validación), con tres diferencias:
- partición test, que exige `--autorizo-test`;
- solo las corridas de rivales listadas en el manifiesto `congelamiento_pretest.json`, cuyo SHA-256 debe coincidir con
  el `best_sha256` de su result.json; el original se evalúa aparte, en CPU, con todas sus variantes de inferencia
  (maestria/deep_learning/entregable_3/test_final/inferencia_test_original.py del repo de estudio);
- por imagen guarda Dice, IoU (del E2) y HD95 (metricas_diagnostico_e2.border_metrics, la misma función del E2).

Reanudable: una corrida con CSV y sello idénticos no se recalcula. Si el sello existe con otra identidad, aborta.

  python e3/experiments/evaluar_test_campana.py --e2 E2 --e3 E3 --voc VOC --campana CARPETA_CAMPANA \
      --manifiesto congelamiento_pretest.json --autorizo-test
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for nombre in ('e2', 'e3', 'voc', 'campana', 'manifiesto'):
        ap.add_argument('--' + nombre, type=Path, required=True)
    ap.add_argument('--autorizo-test', action='store_true')
    args = ap.parse_args()
    assert args.autorizo_test, 'Evaluación final en test: requiere --autorizo-test'
    sys.path[:0] = [str(args.e2 / 'scripts'), str(args.e3), str(args.e3 / 'training')]
    import numpy as np
    import torch
    import cv2
    from dataset_ready import load_example, partition, metrics
    from metricas_diagnostico_e2 import border_metrics
    from modelos_e2 import MODELS_E2, main_logits
    from compactas_e2 import construir_red
    assert cv2.__version__ == '4.11.0'
    man = json.loads(args.manifiesto.read_text(encoding='utf-8'))
    sha_man = sha(args.manifiesto)
    rivales = [c for c in man['corridas'] if c['familia'] == 'rival']
    assert len(rivales) == 100, f'se esperaban 100 corridas de rivales, hay {len(rivales)}'
    with (args.campana / 'inventario_campana.csv').open(encoding='utf-8') as f:
        inventario = {(r['modelo'], int(r['semilla'])): r for r in csv.DictReader(f)}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows = partition('test', allow_test=True)
    data = [(row, *load_example(row, data_root=args.voc)) for row in rows]
    out = args.campana / 'evaluacion_test'
    out.mkdir(exist_ok=True)
    resumen = []
    for c in rivales:
        name, seed = c['modelo'], int(c['semilla'])
        run = inventario[(name, seed)]
        folder = Path(run['directorio'])
        result = json.loads((folder / 'result.json').read_text())
        cfg = json.loads((folder / 'config.json').read_text())
        checkpoint = folder / result['best_file']
        assert result['best_sha256'] == sha(checkpoint) and c['sha256'] in (None, result['best_sha256']),             f'checkpoint distinto del registrado: {name} {seed}'
        destino = out / f'{name}_s{seed}.csv'
        sello = destino.with_suffix('.json')
        identidad = {'checkpoint_sha256': result['best_sha256'], 'script': sha(Path(__file__)), 'manifiesto': sha_man,
                     'data': sha(args.e2 / 'resultados/preentrenamiento/test.csv'),
                     'normalizacion': sha(args.e2 / 'resultados/preentrenamiento/normalization_train.json'),
                     'opencv': cv2.__version__, 'torch': torch.__version__,
                     'dispositivo': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}
        if sello.exists():
            previo = json.loads(sello.read_text())
            assert previo['identity'] == identidad and previo['csv_sha256'] == sha(destino), \
                f'{name} {seed}: el test ya se evaluó con otra identidad; no se repite'
            resumen.append(previo)
            continue
        torch.manual_seed(20261118)
        if name in ['fcn', 'unet', 'segnet']:
            t = cfg['tarea']
            model = construir_red(name, t['w'], t['b'], t['dropout_p'])
        else:
            model = MODELS_E2[name]()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'], strict=True)
        model = model.to(device).eval()
        filas, grupos = [], defaultdict(list)
        with torch.no_grad():
            for row, x, y, v in data:
                prob = main_logits(model(torch.from_numpy(x[None]).to(device))).sigmoid()[0, 0].cpu().numpy()
                m = metrics(prob, y, v)
                hd = border_metrics((prob >= 0.5).astype(np.float32), y, v.astype(bool))['HD95']
                p, t_, vv = prob >= 0.5, y > 0, v.astype(bool)
                filas.append(dict(modelo=name, semilla=seed, id=row['id'], group_id=row['group_id'],
                                  area_gt=int(t_.sum()), Dice=m['Dice'], IoU=m['IoU'], HD95=float(hd),
                                  TP=int((p & t_ & vv).sum()), FP=int((p & ~t_ & vv).sum()),
                                  FN=int((~p & t_ & vv).sum())))
                grupos[row['group_id']].append(m['Dice'])
        with destino.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
        registro = {'modelo': name, 'semilla': seed, 'identity': identidad, 'csv_sha256': sha(destino),
                    'imagenes': len(filas), 'grupos': len(grupos),
                    'dice_test': float(np.mean([np.mean(g) for g in grupos.values()])), 'test_evaluado': True}
        sello.write_text(json.dumps(registro, indent=2), encoding='utf-8')
        resumen.append(registro)
        print(name, seed, 'Dice test', round(registro['dice_test'], 4), flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    (out / 'resumen.json').write_text(json.dumps(resumen, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
