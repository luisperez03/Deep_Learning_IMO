"""Entrena UNet-AT v3 y su control (enmienda del 2026-11-29; experiments/design_log.md, fila 6; src/modelo_v3.py).

Brazos:
- unet3_v3: U-Net a0593 + cabeza de mascara + cabezas P y T con C1 como perdida auxiliar (LAMBDA_AUX = 0,1).
- unet3_control: la misma red sin la perdida auxiliar (LAMBDA_AUX = 0).

Receta de rival (la de la U-Net a0593 en la busqueda de arquitectura del E2, sin cambios): Adam, lr 3e-4, wd 0,
lote 2, 30 epocas, paciencia 5, mismo orden de lotes por semilla y epoca (experimento_e2_colab.training_batches),
sin aumentos. El checkpoint se elige por el Dice medio por grupo en validacion de la MASCARA (sigmoid >= 0,5), igual
que evaluate_validation del E2; C2 no entra en la seleccion. Al terminar, con el mejor checkpoint, se escribe el Dice
por imagen en validacion de cada salida en el formato de evaluacion_validacion:
- unet3_v3_s<semilla>.csv (mascara unida a C2 chico: la salida del modelo), unet3_v3_mascara_s<semilla>.csv;
- unet3_control_s<semilla>.csv.
No abre test.

Reutiliza de training/entrenar_original.py el arnes (cargar_arnes, verificar_datos, Datos) y su formato de
config.json, last.pt, best_epoch_XXX.pt, history.json y result.json, con reanudacion.

Uso en GPU:   python entrenar_v3.py --brazo v3 control --seeds 11 23 ... --output /content/salida_v3
Humo en CPU:  python entrenar_v3.py --cpu-smoke --max-images 8 --epochs 2 --seeds 11 --brazo v3 control --output X
"""
import argparse
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

E3 = Path(__file__).resolve().parents[1]
for _r in (str(E3), str(E3 / "training")):
    if _r not in sys.path:
        sys.path.insert(0, _r)
import entrenar_original as EO  # noqa: E402

RECETA_A0593 = {"optimizer": "Adam", "lr": 0.0003, "weight_decay": 0.0}
BRAZOS = {"v3": 0.1, "control": 0.0}
SEMILLA_VALIDACION = EO.SEMILLA_VALIDACION


def firma_codigo(e2_scripts):
    H = EO.H
    e3 = {str(p.relative_to(E3)).replace("\\", "/"): H.sha(p) for p in sorted((E3 / "src").glob("*.py"))}
    for f in ("training/entrenar_v3.py", "training/entrenar_original.py", "training/compactas_e2.py"):
        e3[f] = H.sha(E3 / f)
    e2 = {n: H.sha(Path(e2_scripts) / n) for n in
          ("experimento_e2_colab.py", "dataset_ready.py", "modelos_base.py", "preparar_base.py", "inicio_voc.py")}
    return {"e3": H.digest(e3), "e2_arnes": H.digest(e2), "opencv": EO.G.cv2.__version__}


def tensores_mascara(datos, filas, device):
    y = torch.from_numpy(np.stack([datos.y[f["id"]] for f in filas]).astype(np.float32))[:, None].to(device)
    v = torch.from_numpy(np.stack([datos.v[f["id"]] for f in filas]))[:, None].to(device)
    return y, v


@torch.no_grad()
def validar_mascara(modelo, datos, device):
    """Dice por imagen de sigmoid(head) >= 0,5, promedio por grupo y luego de los grupos (evaluate_validation)."""
    modelo.eval()
    agrupado = defaultdict(list)
    dispositivos = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=dispositivos):
        torch.manual_seed(SEMILLA_VALIDACION)
        for f in datos.filas:
            x = torch.from_numpy(datos.x[f["id"]][None]).to(device)
            p = torch.sigmoid(modelo(x))[0, 0].cpu().numpy()
            agrupado[f["group_id"]].append(EO.DS.metrics(p, datos.y[f["id"]], datos.v[f["id"]])["Dice"])
    return float(np.mean([np.mean(v) for v in agrupado.values()]))


@torch.no_grad()
def evaluacion_final(modelo, datos, device, brazo, semilla, dest):
    """Escribe los CSV por imagen de validacion con el mejor checkpoint. Devuelve el Dice por grupo de cada salida."""
    from src.modelo_v3 import salida_v3
    modelo.eval()
    salidas = ["unet3_v3", "unet3_v3_mascara"] if brazo == "v3" else ["unet3_control"]
    filas = {s: [] for s in salidas}
    for f in datos.filas:
        i = f["id"]
        x = torch.from_numpy(datos.x[i][None]).to(device)
        mp, P = modelo.mascara_y_P(x)
        m, v3 = salida_v3(mp[0, 0].cpu().numpy(), P[0, 0].cpu().numpy(), datos.v[i])
        pred = {"unet3_v3": v3, "unet3_v3_mascara": m, "unet3_control": m}
        for s in salidas:
            sc = EO.DS.metrics(pred[s].astype(np.float32), datos.y[i], datos.v[i])
            filas[s].append({"modelo": s, "semilla": semilla, "id": i, "group_id": f["group_id"], **sc})
    resumen = {}
    for s, rows in filas.items():
        with open(dest / f"{s}_s{semilla}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["modelo", "semilla", "id", "group_id", "Dice", "IoU", "mIoU", "accuracy"])
            w.writeheader()
            w.writerows(rows)
        g = defaultdict(list)
        for r in rows:
            g[r["group_id"]].append(r["Dice"])
        resumen[s] = float(np.mean([np.mean(v) for v in g.values()]))
    return resumen


def entrenar(brazo, semilla, output, config, identity, device, train, val):
    from src.modelo_v3 import UNetV3, perdida_v3, LAMBDA_AUX, AREA_CHICA
    H = EO.H
    lam = BRAZOS[brazo]
    assert brazo == "control" or lam == LAMBDA_AUX
    nombre = f"unet3_{brazo}"
    H.setup_seed(semilla)
    dest = Path(output) / f"{nombre}_seed{semilla}"
    dest.mkdir(parents=True, exist_ok=True)
    spec = {"name": nombre, "seed": semilla, "config": config, "identity": identity, "environment": H.environment(),
            "modelo": {"red": "U-Net a0593 (64, 256, 256)/(0, 0, 1), p 0,2", "lambda_aux": lam, "g0": EO.G.G0,
                       "area_chica": AREA_CHICA, "seleccion": "Dice por grupo de la mascara en validacion",
                       "perdida": "Lmask (E2) + lambda_aux * (5 Ls + 10 Lt + Lb) con etiquetas C1"}}
    huella = H.digest(spec)
    cfg_file = dest / "config.json"
    if cfg_file.exists():
        if json.loads(cfg_file.read_text())["fingerprint"] != huella:
            raise RuntimeError(f"Corrida incompatible: {dest}")
    else:
        H.atomic_json(cfg_file, {"fingerprint": huella, **spec})
    last = dest / "last.pt"
    if (dest / "result.json").exists():
        res = json.loads((dest / "result.json").read_text())
        if res.get("fingerprint") != huella or not res.get("completed"):
            raise RuntimeError("Resultado incompatible")
        return res
    modelo = UNetV3().to(device)
    optimizador = H.make_optimizer(modelo, config["models"]["unet"])
    inicio, mejor, sin_mejora, historia, mejor_archivo = 0, -1.0, 0, [], None
    if last.exists():
        g = torch.load(last, map_location="cpu", weights_only=False)
        if g["fingerprint"] != huella:
            raise RuntimeError("Checkpoint incompatible")
        modelo.load_state_dict(g["model"])
        optimizador.load_state_dict(g["optimizer"])
        inicio, mejor, sin_mejora, historia, mejor_archivo = (g["epoch"] + 1, g["best"], g["stale"], g["history"],
                                                              g["best_file"])
        H.restore_rng(g["rng"])
    for epoca in range(inicio, config["epochs"]):
        if sin_mejora >= config["patience"]:
            break
        modelo.train()
        t0, suma, vistas = time.perf_counter(), 0.0, 0
        for filas in H.training_batches(train.filas, semilla, epoca, config["batch_size"]):
            x, obj = train.lote(filas, device)
            y, v = tensores_mascara(train, filas, device)
            optimizador.zero_grad(set_to_none=True)
            perdida = perdida_v3(modelo(x), obj, y, v, H.binary_loss, lam)
            if not torch.isfinite(perdida):
                raise RuntimeError("Perdida no finita")
            perdida.backward()
            optimizador.step()
            suma += perdida.item() * len(filas)
            vistas += len(filas)
        t_entreno = time.perf_counter() - t0
        puntaje = validar_mascara(modelo, val, device)
        if puntaje > mejor:
            mejor, sin_mejora = puntaje, 0
            mejor_archivo = f"best_epoch_{epoca + 1:03d}.pt"
            H.atomic_torch(dest / mejor_archivo, {"model": modelo.state_dict(), "epoch": epoca, "fingerprint": huella})
        else:
            sin_mejora += 1
        historia.append({"epoch": epoca + 1, "train_loss": suma / vistas, "val_group_Dice": puntaje,
                         "seconds": time.perf_counter() - t0, "seconds_train": t_entreno})
        H.atomic_torch(last, {"fingerprint": huella, "epoch": epoca, "model": modelo.state_dict(),
                              "optimizer": optimizador.state_dict(), "best": mejor, "stale": sin_mejora,
                              "history": historia, "best_file": mejor_archivo, "rng": H.rng_state()})
        H.atomic_json(dest / "history.json", historia)
        for viejo in dest.glob("best_epoch_*.pt"):
            if viejo.name != mejor_archivo:
                viejo.unlink()
        print(f"{nombre} seed={semilla} epoch={epoca + 1} loss={suma / vistas:.4f} val={puntaje:.5f} "
              f"({historia[-1]['seconds']:.1f} s; entrenamiento {t_entreno:.1f} s)", flush=True)
    guardado = torch.load(dest / mejor_archivo, map_location="cpu", weights_only=False)
    modelo.load_state_dict(guardado["model"])
    t0 = time.perf_counter()
    final = evaluacion_final(modelo, val, device, brazo, semilla, dest)
    res = {"completed": True, "fingerprint": huella, "model": nombre, "brazo": brazo, "seed": semilla,
           "best_val_group_Dice": mejor, "val_group_Dice_final": final, "seconds_eval_final": time.perf_counter() - t0,
           "epochs_completed": len(historia), "best_file": mejor_archivo,
           "parameters": sum(p.numel() for p in modelo.parameters()),
           "last_sha256": H.sha(last), "best_sha256": H.sha(dest / mejor_archivo)}
    H.atomic_json(dest / "result.json", res)
    print(json.dumps(res), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brazo", nargs="+", default=["v3", "control"], choices=list(BRAZOS))
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--voc", default=str(EO.VOC))
    ap.add_argument("--e2-scripts", default=str(EO.E2_SCRIPTS))
    a = ap.parse_args(argv)
    e2_scripts = EO.cargar_arnes(a.e2_scripts)
    if a.cpu_smoke:
        if not a.max_images or a.max_images > 64:
            raise RuntimeError("--cpu-smoke exige --max-images (hasta 64)")
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Requiere GPU; para un humo usa --cpu-smoke --max-images N")
        if a.max_images or a.epochs:
            raise RuntimeError("--max-images y --epochs son solo para --cpu-smoke")
        device = torch.device("cuda")
    config = copy.deepcopy(json.loads((EO.H.PROJECT / "config/experimento_e2.json").read_text()))
    config["models"]["unet"] = dict(RECETA_A0593)
    config["epochs"], config["patience"] = 30, 5
    if a.epochs:
        config["epochs"] = a.epochs
    if a.max_images:
        config["max_images"] = a.max_images
    EO.H.verify_sources()
    tr, va = EO.DS.partition("train"), EO.DS.partition("val")
    if a.max_images:
        tr, va = tr[:a.max_images], va[:a.max_images]
    identity = {**firma_codigo(e2_scripts), "data": EO.verificar_datos({"train": tr, "val": va}, a.voc)}
    Path(a.output).mkdir(parents=True, exist_ok=True)
    val = EO.Datos(va, a.voc, nombre="val")
    train = EO.Datos(tr, a.voc, EO.G.objetivos_de("dbnet_at"), nombre="train (objetivos C1)")
    res = [entrenar(b, s, a.output, config, identity, device, train, val) for s in a.seeds for b in a.brazo]
    return res


if __name__ == "__main__":
    main()
