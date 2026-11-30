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

(sec-resultados)=
# Resultados

```{admonition} Actualización del 30 de noviembre: campaña completa y test
:class: note
La campaña quedó completa: 120 de 120 corridas verificadas en validación ({ref}`sec-avance-colab`). El original se
evaluó una sola vez en test: la hipótesis queda refutada y la ablación muestra que C2 aporta y C1 resta
({ref}`sec-test-original`). Contra los diez rivales, también evaluados una sola vez en test, UNet-AT no supera a ninguno y cinco son significativamente mejores.
```


## Benchmark histórico de las diez redes (E2)

Todas las cifras de esta sección salen de `data/tabla_maestra.csv`, la misma tabla que lee el dashboard
(`src/data.py`); no hay medias copiadas a mano. La tabla se genera con `experiments/generar_tabla_maestra.py` desde los
resultados del E2 y verifica que el Dice recalculado reproduzca el del E2.

```{code-cell} python3
:tags: [hide-input]
# Tabla principal del benchmark: se lee de data/tabla_maestra.csv (versionado) y se ordena por Dice en test.
import hashlib
from pathlib import Path
import pandas as pd

csv = Path("..") / "data" / "tabla_maestra.csv"
print("SHA-256 de tabla_maestra.csv:", hashlib.sha256(csv.read_bytes()).hexdigest())
t = pd.read_csv(csv)
cols = ["nombre", "dice_test", "de_semillas", "ic95_inf", "ic95_sup", "iou_test", "parametros", "gflops", "estado"]
tabla = t[cols].sort_values("dice_test", ascending=False, na_position="last").reset_index(drop=True)
tabla.columns = ["Modelo", "Dice test", "DE entre semillas", "IC95 inf", "IC95 sup", "IoU test",
                 "Parámetros", "GFLOPs", "Estado"]
display(tabla.style.format({"Dice test": "{:.4f}", "DE entre semillas": "{:.4f}", "IC95 inf": "{:.4f}",
                            "IC95 sup": "{:.4f}", "IoU test": "{:.4f}", "Parámetros": "{:,.0f}",
                            "GFLOPs": "{:.2f}"}, na_rep="pendiente").hide(axis="index"))
```

```{code-cell} python3
:tags: [hide-input]
# Figura 1: Dice en test por red, con intervalo de confianza del 95 % por grupos (barras de error).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = t.dropna(subset=["dice_test"]).sort_values("dice_test")
err = [d["dice_test"] - d["ic95_inf"], d["ic95_sup"] - d["dice_test"]]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(d["nombre"], d["dice_test"], xerr=err, color="#4C78A8", capsize=3)
ax.set_xlim(0.6, 1.0)
ax.set_xlabel("Coeficiente de Dice en test (adimensional, 0 a 1)")
ax.set_ylabel("Red")
ax.set_title("Figura 1. Dice en test por red (media sobre semillas; IC 95 % por grupos)")
fig.tight_layout()
from io import BytesIO
from IPython.display import Image
buffer = BytesIO()
fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
display(Image(data=buffer.getvalue()))
plt.close(fig)
```

*Figura 1.* Dice por grupo en test de cada red. Las filas sin valor (el modelo original) no se dibujan hasta que existan
sus corridas.

## Modelo original frente a los diez rivales

La familia confirmatoria (protocolo, §5) se evaluó una sola vez en test, sobre las cien corridas de los rivales
(evaluadas en Colab con el arnés de la campaña, que verifica el SHA-256 de cada checkpoint) y las veinte del original
({ref}`sec-test-original`). Cada contraste es pareado por grupo: la diferencia $d_j$ es el Dice por grupo de UNet-AT
menos el del rival, con las tres pruebas del protocolo (Wilcoxon de rangos con signo, bootstrap pareado por grupos con
10.000 réplicas y semilla 20261130, y t pareado) y Holm con m = 10 sobre cada una. El detalle de las tres pruebas, con
los p crudos y ajustados, Shapiro-Wilk y la diferencia mínima detectable, está en
`test_final/resultados_test/resultados_test.md`, generado por `experiments/analizar_test_e3.py`.

```{code-cell} python3
:tags: [hide-input]
import json
from pathlib import Path
import pandas as pd
t = json.loads(Path('../data/test_original.json').read_text(encoding='utf-8'))
v1 = next(m for m in t['modelos'] if m['clave'] == 'v1_dbnet_at:dbnet_at')

def lectura(c):
    if c['supera']:
        return 'UNet-AT lo supera'
    if c['p_max_holm'] < 0.05 and c['ic95'][1] < 0:
        return 'el rival es mejor'
    return 'sin diferencia decisiva'

filas = [{'Rival': r['nombre'], 'Dice por grupo': round(r['dice'], 4), 'Tercil chico': round(r['dice_chico'], 4),
          'd (v1 − rival)': round(r['v1']['media_d'], 4),
          'IC 95 %': f"[{r['v1']['ic95'][0]:.4f}, {r['v1']['ic95'][1]:.4f}]",
          'p máx. (Holm)': round(r['v1']['p_max_holm'], 4), 'δ de Cliff': round(r['v1']['cliff'], 3),
          'Conclusión': lectura(r['v1'])} for r in sorted(t['rivales'], key=lambda r: -r['dice'])]
print(f"UNet-AT v1: Dice por grupo {v1['dice']:.4f}; tercil chico {v1['dice_chico']:.4f}")
display(pd.DataFrame(filas).style.hide(axis='index'))
print('R3 (supera a los diez):', 'cumple' if t['R3_supera_a_los_10'] else 'no cumple')
```

UNet-AT no supera a ningún rival. Cinco rivales son significativamente mejores, con diferencias de 0,03 a 0,075 de
Dice por grupo, y frente a los otros cinco no hay diferencia que cumpla el criterio. El resultado es coherente con la
hipótesis refutada: el original rinde por debajo de su propia base, y la base queda en la mitad baja del grupo.
Cambiar de métrica después de ver el resultado no cambiaría el veredicto, que el protocolo fija en el Dice por grupo;
como descripción, con IoU el original queda penúltimo y con HD95 octavo de trece.

**Supuestos.** Los grupos son la unidad independiente; los pares se forman por grupo, no por imagen. El t pareado
supone normalidad de $d_j$ y se reporta Shapiro-Wilk; por eso el veredicto exige que las tres pruebas coincidan.

**Condición de superioridad** (protocolo, §5): el mayor de los tres p ajustados es menor que 0,05, la diferencia media
es al menos 0,02, $\lvert\delta\rvert\ge 0{,}147$ y el límite inferior del IC 95 % es mayor que 0 {cite:p}`holm1979`
{cite:p}`wilcoxon1945` {cite:p}`cliff1993`.

## Complementos que no deciden

```{code-cell} python3
:tags: [hide-input]
f = t['friedman']
nombres = {r['clave']: r['nombre'] for r in t['rivales']} | {'v1_dbnet_at:dbnet_at': 'UNet-AT v1'}
print(f"Friedman: χ² = {f['chi2']:.1f}; Iman-Davenport F = {f['iman_davenport_F']:.1f}; p = {f['p']:.2g}; "
      f"diferencia crítica de Nemenyi = {f['nemenyi_cd']:.3f}")
display(pd.DataFrame([{'Modelo': nombres[k], 'Rango medio (1 = mejor)': round(v, 2)}
                      for k, v in sorted(f['rango_medio'].items(), key=lambda x: x[1])]).style.hide(axis='index'))
```

Friedman con la corrección de Iman-Davenport rechaza que los once modelos rindan igual {cite:p}`demsar2006`. UNet-AT
tiene el peor rango medio; la diferencia con la U-Net compacta, la mejor, supera con holgura la diferencia crítica de
Nemenyi. Es una descripción del conjunto y no reemplaza a la familia confirmatoria.
