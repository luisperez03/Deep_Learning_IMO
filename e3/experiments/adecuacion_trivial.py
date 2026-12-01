"""Adecuación frente a los predictores triviales (requisito 5 del estándar): máscara vacía y máscara mayoritaria.

  python e3/experiments/adecuacion_trivial.py RUTA/masks_binary

En una máscara binaria, la clase mayoritaria de cada imagen de test es el fondo, así que el predictor mayoritario es
la máscara vacía. Su Dice es 0 en toda imagen con al menos un píxel de rótulo (2|A∩B| / (|A|+|B|) con A vacía). El
script comprueba sobre las 218 máscaras de test (no usa ningún modelo ni predicción) que ninguna está vacía y que el
fondo es mayoritario en todas; entonces el Dice por grupo de ambos triviales es 0 y cualquier modelo con Dice > 0 los
supera. Escribe experiments/adecuacion_trivial.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

carpeta = Path(sys.argv[1])
archivos = sorted(carpeta.glob("*.png"))
frac = np.array([(np.array(Image.open(f)) > 0).mean() for f in archivos])
res = {
    "mascaras": len(archivos),
    "mascaras_vacias": int((frac == 0).sum()),
    "fondo_mayoritario_en_todas": bool((frac < 0.5).all()),
    "fraccion_rotulo_media": round(float(frac.mean()), 4),
    "fraccion_rotulo_max": round(float(frac.max()), 4),
    "dice_mascara_vacia": 0.0 if (frac > 0).all() else None,
    "dice_mascara_mayoritaria": 0.0 if (frac > 0).all() and (frac < 0.5).all() else None,
}
(Path(__file__).parent / "adecuacion_trivial.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
print(json.dumps(res, indent=2))
