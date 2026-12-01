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

(sec-novedad)=
# Revisión de novedad

Mecanismo evaluado: encogimiento del núcleo atenuado por el radio inscrito (C1) y expansión consistente en inferencia
como punto fijo con expansión en inglete (C2), sobre la representación de DBNet {cite:p}`liao2020dbnet`, aplicado a la
segmentación binaria de rótulos de mercancías peligrosas.

## Cadenas de búsqueda y matriz

Ocho cadenas (C1 a C8) combinan al menos dos de tres ejes: el mecanismo, el problema de aplicación y los sinónimos en
inglés y español. El texto de cada cadena, la lógica por fuente y el código que las envió están en
`experiments/novedad/cadenas.md` y `experiments/novedad/buscar.py`; las respuestas crudas, en
`experiments/novedad/resultados/` (OpenAlex, arXiv, Semantic Scholar, OpenReview, GitHub y Hugging Face Hub).

```{code-cell} python3
:tags: [hide-input]
# Matriz fuente x cadena: número de archivos de respuesta guardados por cada combinación.
from pathlib import Path
import pandas as pd

res = Path("..") / "experiments" / "novedad" / "resultados"
filas = []
for f in sorted(res.glob("*__*.json")):
    fuente, cadena = f.stem.split("__", 1)
    filas.append({"fuente": fuente, "cadena": cadena})
m = pd.DataFrame(filas)
display(pd.crosstab(m["fuente"], m["cadena"]))
```

## Trabajos más cercanos

La lectura de texto completo (`experiments/novedad/lectura_okr.md` y `experiments/novedad/declaracion.md`) deja tres
antecedentes que acotan lo que puede reclamarse:

- **OKR** (Ma et al., ICASSP 2023, doi 10.1109/ICASSP49357.2023.10094734) ya erosiona el núcleo según el grosor de la
  instancia y calcula la dilatación desde la geometría del núcleo para invertir esa erosión, con una fórmula cerrada
  exacta para rectángulos. La idea de erosionar según el grosor no es nueva.
- **ADNet** (IEEE TMM 2023) ya hace que la expansión dependa de la instancia y deshaga el encogimiento, con una cabeza
  que regresa el factor por píxel.
- **Jiang et al.** (IEEE Access 2020) ya expanden en inglete, con una distancia por instancia que predice una cabeza.

Lo que no apareció en la búsqueda es la combinación que define a UNet-AT: la inversa resuelta como punto fijo de la
propia regla de encogimiento, sin cabeza ni parámetros aprendidos, con la demostración de inversión exacta en polígonos
convexos ({ref}`sec-teorema`), sobre una regla de encogimiento atenuada diseñada para cumplir la condición de
invertibilidad, y su aplicación a rótulos de mercancías peligrosas. La diferencia con OKR es de mecanismo, no solo de
aplicación, y se midió: en test, la expansión C2 completa se comparó con la dilatación de OKR sobre los mismos
checkpoints ({ref}`sec-test-original`).

## Declaración de novedad

> Al mejor de nuestro conocimiento y según la búsqueda descrita, no se encontraron estudios que apliquen el modelo
> propuesto (encogimiento del núcleo atenuado por el radio inscrito y expansión consistente en inferencia, resuelta como
> punto fijo con expansión en inglete, sobre la representación de binarización diferenciable) a la segmentación de
> rótulos de mercancías peligrosas en fotografías.

**Alcance de la búsqueda.** Cubre fuentes abiertas (OpenAlex, arXiv, Semantic Scholar, OpenReview, GitHub y Hugging
Face Hub), el rastreo de citas y la lectura de texto completo de OKR por acceso institucional. No se ejecutaron las
cadenas en Scopus, Web of Science e IEEE Xplore (sintaxis preparada en
`experiments/novedad/pendiente_bases_suscripcion.md`) ni la verificación por un tercero ajeno al diseño
(`experiments/novedad/guia_verificador.md`). Ambas carencias se declaran en {ref}`sec-limitaciones`; la declaración
vale solo para la búsqueda descrita.
