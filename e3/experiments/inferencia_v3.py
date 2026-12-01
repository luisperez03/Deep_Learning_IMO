"""Inferencia de UNet-AT v3 y de su control (base_v3) para el evaluador de test, con la salida declarada en
experiments/protocolo_v3.md (etiqueta e3-protocolo-v3). No cambia ni reimplementa la regla: llama a
src/modelo_v3.salida_v3, la misma funcion que escribio los CSV de validacion en entrenar_v3.py.

- cargar_v3(checkpoint) -> modelo: UNetV3 en modo eval con los pesos del best_epoch_XXX.pt (clave 'model'). Sirve
  para v3 y para base_v3: es la misma clase; el control solo tiene P y T sin entrenar.
- predecir_v3(modelo, x, v, salida="v3") -> mascara bool (H, W).
    x: la imagen como la devuelve dataset_ready.load_example (numpy CHW float32, normalizada) o tensor (1, 3, H, W).
    v: zona valida bool (H, W).
    salida="v3": mascara (sigmoide >= 0,5) unida a los componentes de C2 con area < 719 px. Es la salida de v3.
    salida="mascara": solo la mascara. Es la salida de base_v3 y la secundaria de v3 (unet3_v3_mascara).

Archivo aparte de src/ a proposito: src/*.py entra en la huella del codigo congelado (congelamiento_v3.md).
"""
import sys
from pathlib import Path

import numpy as np
import torch

E3 = Path(__file__).resolve().parents[1]
for _r in (str(E3), str(E3 / "training")):
    if _r not in sys.path:
        sys.path.insert(0, _r)
from src.modelo_v3 import UNetV3, salida_v3  # noqa: E402


def cargar_v3(checkpoint, device="cpu"):
    g = torch.load(checkpoint, map_location="cpu", weights_only=False)
    modelo = UNetV3()
    modelo.load_state_dict(g["model"])
    return modelo.to(device).eval()


@torch.no_grad()
def predecir_v3(modelo, x, v, salida="v3"):
    if salida not in ("v3", "mascara"):
        raise ValueError("salida debe ser 'v3' o 'mascara'")
    if not isinstance(x, torch.Tensor):
        x = torch.from_numpy(np.asarray(x, np.float32))
    if x.dim() == 3:
        x = x[None]
    x = x.to(next(modelo.parameters()).device)
    mp, P = modelo.mascara_y_P(x)
    m, v3 = salida_v3(mp[0, 0].cpu().numpy(), P[0, 0].cpu().numpy(), np.asarray(v, bool))
    return v3 if salida == "v3" else m
