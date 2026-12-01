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

(sec-reproducibilidad)=
# Lista de verificación de reproducibilidad

## Entorno de esta construcción

```{code-cell} python3
:tags: [hide-input]
# Versiones del software con el que se construyó este libro y huella de la tabla principal.
import hashlib, platform, sys
from importlib import metadata
from pathlib import Path

print("Python:", sys.version.split()[0], "| sistema:", platform.platform(), "| CPU:", platform.processor() or "n/d")
for p in ["numpy", "pandas", "matplotlib", "jupyter-book", "myst-nb", "sphinx"]:
    try:
        print(f"{p}: {metadata.version(p)}")
    except metadata.PackageNotFoundError:
        print(f"{p}: no instalado")
csv = Path("..") / "data" / "tabla_maestra.csv"
print("SHA-256 tabla_maestra.csv:", hashlib.sha256(csv.read_bytes()).hexdigest())
```

## Estado operativo vigente

La secuencia v4 y el lanzador único conservan checkpoints por época y permiten reanudar. La identidad registra la versión de OpenCV 4.11 y las huellas del código; un cambio de identidad impide reutilizar silenciosamente un checkpoint. La prueba local reducida de entrenamiento y reanudación exacta aprobó en CPU; no acredita por sí sola determinismo entre GPU o plataformas.

La campaña prevista comprende 120 corridas: 20 del original y 100 de rivales. Las 55 nuevas de rivales completan las compactas y corrigen SegFormer; no basta añadir cinco semillas indiscriminadamente a cada resultado histórico. La auditoría y las predicciones de validación son etapas separadas. Los tiempos finales, aceleradores realmente asignados y resultados deben leerse de sus registros, sin asumir que todas las sesiones usarán L4.

El libro usa resultados livianos y no entrena modelos al compilar. La demostración de test contiene 2.180 máscaras verificadas de diez redes; su inventario está en `data/demo_test_verificacion.json`. Las 218 fotografías de test viajan con el tablero publicado, con la licencia MIT de HAZMAT-13.

## Lista de verificación

La tabla resume el estado de cada ítem al cierre. Las corridas que se reportan son las de la secuencia v4. El congelamiento quedó verificado contra la etiqueta `e3-protocolo-v2`, y la reproducción
independiente de las cifras publicadas está en {ref}`sec-anexo-reproduccion`.


```{list-table} Lista de verificación de reproducibilidad
:header-rows: 1
:name: tab-reproducibilidad

* - Ítem
  - Estado
  - Dónde
* - Versiones de software
  - Entrenamiento: `requirements-train.txt` (torch 2.5.1, numpy 1.26.4, timm 1.0.15, ...). Dashboard: `requirements.txt`. Libro: `book/requirements.txt`
  - Archivos citados
* - Hardware
  - Entrenamiento en GPU NVIDIA L4 (Colab) para las semillas del E3; latencias del E2 en CPU AMD Ryzen 5 PRO 6650U y GPU (nota de `tabla_maestra_meta.json`). VM-UNet exige CUDA
  - `data/tabla_maestra_meta.json`
* - Semillas
  - 11, 23, 37, 53, 71, 89, 97, 101, 103, 107; reserva 127, 131, 137, 139, 149
  - `experiments/protocolo.md`, §3
* - Determinismo
  - No verificado: no se registraron los indicadores `torch.use_deterministic_algorithms` y de cuDNN del arnés ni se hizo la prueba de dos corridas con igual semilla. La reproducibilidad se apoya en checkpoints con SHA-256, no en reentrenar
  - {ref}`sec-limitaciones`
* - Rangos de hiperparámetros
  - Receta fija por red, sin búsqueda en los rivales (Adam, lr 1e-3, lote 2, hasta 30 épocas, paciencia 5); el original recibe lo mismo. Sensibilidad a $g_0\in\{2, 8\}$ px, exploratoria
  - `experiments/protocolo.md`, §2 y §10
* - Número de ejecuciones
  - 10 semillas por modelo (5 del E2 más 5 del E3) y por brazo del original
  - `experiments/protocolo.md`, §3
* - Dispersión
  - DE entre semillas e IC 95 % por grupos en la tabla principal
  - {ref}`sec-resultados`
* - Datos
  - HAZMAT-13 (MIT, MRL 2021): enlace, licencia, cita y huellas en la declaración de datos; las 218 fotografías de test se redistribuyen en el tablero con su licencia
  - `data/DATA_STATEMENT.md`
* - Código
  - <https://github.com/luisperez03/Deep_Learning_IMO>, licencia MIT. Protocolo congelado con la etiqueta `e3-protocolo-v2` (2026-11-24, antes de las corridas); `experiments/verificar_congelamiento.py` comprueba en CI que protocolo, estándar, procedencia y bitácora no cambiaron. Reproducción independiente en {ref}`sec-anexo-reproduccion`
  - `experiments/procedencia.md`, `experiments/verificar_congelamiento.py`
* - Tiempo de cómputo
  - Medido: 3,28 h de L4 por semilla de los rivales (E2) y 28,7 h en las 72 corridas del E3 con tiempo registrado (semillas 6 a 10 de los rivales, compactas a0498 y los dos brazos del original)
  - `data/avance_colab_corridas.csv`
* - Energía estimada
  - Cota superior de unos 2,1 kWh: 28,7 h de GPU por 72 W, la potencia máxima declarada de la L4. No es una medición y no cubre las corridas de la ablación, t4 y v3, que no tienen tiempo en ese registro
  - Celda siguiente
```

```{code-cell} python3
:tags: [hide-input]
# Cota superior de energía: horas de GPU registradas por la potencia máxima de la L4 (72 W).
import pandas as pd
c = pd.read_csv("../data/avance_colab_corridas.csv")
h = c["segundos"].sum() / 3600
print(f"{len(c)} corridas con tiempo registrado: {h:.1f} h de GPU; cota superior {h * 72 / 1000:.2f} kWh")
```

## Reproducción independiente

Procedimiento: una persona ajena al diseño construye la imagen, ejecuta el libro desde cero en el contenedor y
regenera la tabla principal; se reporta la discrepancia máxima entre su tabla y la publicada.

```{code-block} bash
docker build -t e3 .
docker run --rm -v "$PWD/book/_build:/app/book/_build" e3 jupyter-book build book/
```

Discrepancia máxima, por columna numérica $c$ de la tabla principal:

$$
\Delta_{\max} = \max_{j,\,c}\ \bigl\lvert x^{\text{ajena}}_{j,c} - x^{\text{publicada}}_{j,c}\bigr\rvert
$$ (eq-discrepancia)

**Estado.** La reproducción por una persona ajena al diseño con el contenedor no se hizo, de modo que
$\Delta_{\max}$ no está medido. Lo que sí está hecho es la regeneración, sin GPU y desde sus fuentes, de las cifras
publicadas ({ref}`sec-anexo-reproduccion`), y la construcción del contenedor del tablero en su CI. Reentrenar las
semillas 6 a 10 y el original requiere GPU; las cifras del benchmark del E2 se regeneran desde `E3_E2_RESULTADOS` con
`experiments/generar_tabla_maestra.py`. La carencia se declara en {ref}`sec-limitaciones`.
