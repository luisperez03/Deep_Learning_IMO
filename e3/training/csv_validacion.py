"""Escribe el Dice por imagen en validacion de una corrida de entrenar_original.py o entrenar_t4.py, en el formato de
evaluacion_validacion (modelo,semilla,id,group_id,Dice,IoU,mIoU,accuracy), desde el detalle que guarda el mejor
checkpoint (clave 'validation': lo mide evaluar_validacion con el posproceso de la variante). No recalcula nada.

Uso: python csv_validacion.py <carpeta de la corrida> <nombre del modelo>   ->  <carpeta>/<modelo>_s<semilla>.csv
"""
import csv
import json
import sys
from pathlib import Path

import torch

carpeta, modelo = Path(sys.argv[1]), sys.argv[2]
r = json.loads((carpeta / "result.json").read_text())
g = torch.load(carpeta / r["best_file"], map_location="cpu", weights_only=False)
filas = [{"modelo": modelo, "semilla": r["seed"], **{k: d[k] for k in ("id", "group_id", "Dice", "IoU", "mIoU", "accuracy")}}
         for d in g["validation"]]
salida = carpeta / f"{modelo}_s{r['seed']}.csv"
with open(salida, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["modelo", "semilla", "id", "group_id", "Dice", "IoU", "mIoU", "accuracy"])
    w.writeheader()
    w.writerows(filas)
print(salida, len(filas))
