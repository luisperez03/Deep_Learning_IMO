---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec-diseno)=
# Diseño experimental: protocolo y potencia

El protocolo se incluye tal como se congeló en `experiments/protocolo.md`, con la etiqueta `e3-protocolo-v2`
(2026-11-24, antes de las corridas); `experiments/verificar_congelamiento.py` comprueba en CI que no cambió. Las
corridas que se reportan son las de la secuencia v4. La única enmienda posterior es la variante v3, declarada el
2026-11-29 como exploratoria (`experiments/protocolo_v3.md`). La potencia proviene de `experiments/potencia_e3.py` y
`experiments/potencia_e3.json`, con la U-Net histórica como referencia: con la varianza de validación, 9 de los 10
contrastes necesitan más de 10 semillas para una potencia de 0,90 (7 de 10 con la varianza de test).

```{include} ../experiments/protocolo.md
:start-line: 10
```

(sec-potencia)=
## Potencia por contraste

```{code-cell} python3
:tags: [hide-input]
# Lee la potencia precalculada (experiments/potencia_e3.json) y la muestra como tabla.
# El script que la genera es experiments/potencia_e3.py; aquí no se recalcula.
import json
from pathlib import Path
import pandas as pd

raiz = Path("..").resolve()
pot = json.loads((raiz / "experiments" / "potencia_e3.json").read_text(encoding="utf-8"))
cols = ["rival", "sigma_d", "R_necesario", "R_necesario_IC80_sup", "MDD_R10", "potencia_R10"]
nombres = ["Rival", "Desv. est. de la diferencia", "R necesario (alfa Holm, potencia 0,90)",
           "R necesario (cota sup. IC 80 %)", "Diferencia mínima detectable con R = 10", "Potencia con R = 10"]
filas = pd.DataFrame(pot["validacion"]["filas"])[cols]
filas.columns = nombres
print("Contrastes en validación con la U-Net compacta como base; delta =", pot["delta"], "; m =", pot["m"])
display(filas.round(4))
```
