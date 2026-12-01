---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python libro E3
  language: python
  name: python3
---

(sec-test-original)=
# Test del original: evaluación única

Este capítulo informa la parte de la evaluación final que solo involucra al modelo original: la hipótesis (H1a y H1b,
protocolo §6) y la ablación 2³ con el contraste frente a OKR (§8). El contraste confirmatorio contra los diez rivales
(§5) está en {ref}`sec-resultados`.

## Cómo se evaluó

- **Declaración previa.** Cada versión del original se declaró en `test_final/declaraciones.json` antes de la primera
  apertura de test: v1 desde el protocolo congelado (`e3-protocolo-v2`), y t4, su base y la v3 con hora UTC y regla
  de decisión. Las versiones posteriores a ver validación son exploratorias y no reemplazan a v1.
- **Congelamiento.** `congelamiento_pretest.json` fija la lista cerrada de corridas con el SHA-256 de cada checkpoint.
- **Control previo.** Antes de abrir test, cada uno de los 40 checkpoints (20 de v1, 10 de t4 y 10 de base_t4)
  reprodujo su Dice de validación registrado dentro de 0,002; la mayor diferencia fue 0,0005.
- **Una sola vez.** `sello.json` registra la primera apertura (2026-11-30, 04:48 UTC) y la huella de cada corrida
  evaluada; ninguna se evalúa dos veces.
- **Métrica.** Dice por grupo: media de las imágenes de cada grupo en cada semilla y luego media de las diez semillas.
  El tercil chico son los 41 grupos (de 122) con menor área etiquetada media, definidos con las etiquetas, sin modelo.
- **Cálculo.** `test_final/analizar_original_sin_rivales.py` repite, con las mismas funciones y la misma semilla del
  bootstrap (20261130), lo que hará `analizar_test_e3.py`; con datos sintéticos ambos dan cifras idénticas.

```{code-cell} python3
:tags: [hide-input]
import json
from pathlib import Path
import pandas as pd
t = json.loads(Path('../data/test_original.json').read_text(encoding='utf-8'))
display(pd.DataFrame([{'Modelo': m['nombre'], 'Dice por grupo (122)': round(m['dice'], 4),
                       'Tercil chico (41)': round(m['dice_chico'], 4)} for m in t['modelos']]).style.hide(axis='index'))
```

## Hipótesis: refutada

```{code-cell} python3
:tags: [hide-input]
h1a, h1b = t['H1a'], t['H1b']
print(f"H1a (tercil chico, UNet-AT − base): d = {h1a['media_d']:.4f}; IC 95 % [{h1a['ic95'][0]:.4f}, {h1a['ic95'][1]:.4f}]; "
      f"p Wilcoxon {h1a['p_wilcoxon']:.3f}, bootstrap {h1a['p_bootstrap']:.3f}, t {h1a['p_t']:.3f}; cumple: {h1a['cumple']}")
print(f"H1b (122 grupos): d = {h1b['media_d']:.4f}; IC 90 % [{h1b['ic90'][0]:.4f}, {h1b['ic90'][1]:.4f}]; cumple: {h1b['cumple']}")
print('Hipótesis refutada:', t['refutada'])
```

H1a pedía que UNet-AT superara a su base en el tercil chico por al menos 0,02, con las tres pruebas significativas y
el IC 95 % por encima de cero. La diferencia observada es −0,007 y su intervalo contiene el cero: no hay mejora en los
rótulos pequeños. H1b pedía que en los 122 grupos el límite inferior del IC 90 % quedara por encima de −0,02; queda en
−0,029, así que tampoco se sostiene la no inferioridad. Según la regla congelada, basta que falle una para refutar la
hipótesis; fallan las dos. El resultado coincide con lo que anticipaba validación (−0,0215 entre los brazos).

## Ablación 2³

```{code-cell} python3
:tags: [hide-input]
nombres = {'C1': 'C1 (cabeza auxiliar, g0 = 4)', 'C2a': 'C2a (expansión consistente)', 'C2b': 'C2b (inglete)',
           'C1xC2a': 'C1 × C2a', 'C1xC2b': 'C1 × C2b', 'C2axC2b': 'C2a × C2b', 'C1xC2axC2b': 'C1 × C2a × C2b'}
display(pd.DataFrame([{'Efecto': nombres[k], 'Estimación': round(e['efecto'], 4),
                       'IC 95 %': f"[{e['ic95'][0]:.4f}, {e['ic95'][1]:.4f}]"} for k, e in t['efectos'].items()])
        .style.hide(axis='index'))
display(pd.DataFrame([{'Celda': v, 'd (122 grupos)': round(c['todos'], 4), 'p máx. Holm': f"{c['p_todos']:.3g}",
                       'd (tercil chico)': round(c['chico'], 4), 'p máx. Holm ': f"{c['p_chico']:.3g}"}
                      for v, c in t['celdas'].items()]).style.hide(axis='index'))
o = t['okr']
print(f"C2 completa − OKR: {o['todos']['media_d']:.4f} [{o['todos']['ic95'][0]:.4f}, {o['todos']['ic95'][1]:.4f}] en los 122 grupos; "
      f"{o['tercil_chico']['media_d']:.4f} [{o['tercil_chico']['ic95'][0]:.4f}, {o['tercil_chico']['ic95'][1]:.4f}] en el tercil chico")
```

El efecto principal de una pieza es la media de las cuatro celdas que la incluyen menos la media de las cuatro que no.
La segunda tabla compara cada celda con el modelo completo (d = celda − completo), con Holm sobre las siete.

Las predicciones declaradas en {ref}`sec-ablacion` se cumplen o fallan así:

- *Casi toda la ganancia del tercil chico viene de C1*: **falla**. C1 resta 0,028 de Dice en promedio y su intervalo
  no toca el cero.
- *La ventaja desaparece al quitar C1 y no aparece con C1 sin C2a*: **falla en su primera parte**, porque no hay
  ventaja que desaparezca: la celda sin C1 (base con C2) supera al modelo completo.
- *El HD95 del tercil chico baja*: **falla**. La diferencia es −0,49 px con un IC 95 % de −4,96 a 5,17 px y p de
  0,43 a 0,85: no hay cambio detectable en el borde de los rótulos pequeños.

La pieza que sí funciona es la expansión consistente C2a (+0,022). C2 completa supera a la dilatación de OKR (Ma et al., 2023, el trabajo más cercano; {ref}`sec-novedad`) sobre los mismos núcleos
por 0,031 en el conjunto y por 0,075 en el tercil chico, con intervalos lejos del cero. El inglete C2b resta
(−0,019). Las interacciones son pequeñas frente a los efectos principales, salvo C2a × C2b (+0,020), que indica que el
inglete solo deja de restar cuando la expansión es consistente.

## Métricas secundarias

Las secundarias preregistradas (§7) se calculan con `test_final/secundarias_original.py`, con el mismo bootstrap.

| UNet-AT v1 − base | 122 grupos | Tercil chico |
|---|---|---|
| IoU | −0,026 [−0,035; −0,018] | −0,008 [−0,021; 0,005] |
| HD95 (px, menor es mejor) | +1,21 [−0,90; 3,50] | −0,49 [−4,96; 5,17] |

En Dice, los terciles 2 y 3 caen con UNet-AT (0,795 y 0,818 frente a 0,821 y 0,849 de la base). La brecha "tercil
chico − resto" se achica (−0,014 frente a −0,035), pero no porque mejore el tercil chico: lo que baja es el resto. Lo
único que apunta en la dirección del diseño es descriptivo: UNet-AT pierde menos regiones en el tercil chico (8,2 %
frente a 9,5 % de la base), sin que eso alcance a mover el Dice. El Dice por región por intervalos de área no se puede
calcular con los CSV por imagen, que guardan cuántas regiones hay y cuántas se pierden, no el Dice de cada una.

## Versión exploratoria t4

```{code-cell} python3
:tags: [hide-input]
e = t['t4_menos_v1']
print(f"t4: validación {t['val_t4']['media']:.4f} ± {t['val_t4']['de']:.4f} (10 semillas)")
print(f"t4 − v1 en test: {e['media_d']:.4f}; IC 95 % [{e['ic95'][0]:.4f}, {e['ic95'][1]:.4f}]")
for amb, nombre in (('todos', '122 grupos'), ('tercil_chico', 'tercil chico')):
    c = t['t4_menos_base'][amb]
    print(f"t4 − base_t4 ({nombre}): {c['media_d']:.4f}; IC 95 % [{c['ic95'][0]:.4f}, {c['ic95'][1]:.4f}]; "
          f"p Wilcoxon {c['p_wilcoxon']:.3f}, bootstrap {c['p_bootstrap']:.3f}, t {c['p_t']:.3f}")
```

t4 conserva la arquitectura y el brazo `dbnet_at`, con hasta 50 épocas y reducción de la tasa de aprendizaje en meseta.
Se eligió con la semilla 11 en validación entre cuatro configuraciones y se declaró antes de abrir test, así que es
exploratoria. Mejora a v1 en 0,022, pero la receta más larga mejora también a la base: su control con la misma receta
(`base_t4`, brazo `dbnet`, declarado a la vez que t4) llega a 0,8315. Frente a ese control, t4 queda 0,007 por debajo
en los 122 grupos, con el intervalo entero bajo cero, y sin diferencia en el tercil chico. La conclusión de v1 no
depende de la receta: con más entrenamiento, DBNet-AT sigue sin superar a su base. La v3, en familia aparte, se
informa en la sección siguiente.

## Enmienda v3

```{code-cell} python3
:tags: [hide-input]
if 'v3' in t:
    v = t['v3']
    for amb, nombre in (('todos', '122 grupos'), ('tercil_chico', 'tercil chico')):
        c = v['principal'][amb]
        print(f"v3 − base_v3 ({nombre}): {c['media_d']:.4f}; IC 95 % [{c['ic95'][0]:.4f}, {c['ic95'][1]:.4f}]; "
              f"p máx. Holm {c['p_max_holm']:.3g}; a favor: {c['a_favor']}")
    for k, nombre in (('c1_mascara_menos_base', 'C1 (máscara v3 − base_v3)'), ('c2_en_inferencia', 'C2 (v3 − máscara v3)')):
        c = v[k]
        print(f"{nombre}: {c['todos']['media_d']:.4f} en 122 grupos; {c['tercil_chico']['media_d']:.4f} en el tercil chico "
              f"[{c['tercil_chico']['ic95'][0]:.4f}, {c['tercil_chico']['ic95'][1]:.4f}]")
    print(f"v3 − v1: {v['contra_v1']['media_d']:.4f} [{v['contra_v1']['ic95'][0]:.4f}, {v['contra_v1']['ic95'][1]:.4f}]")
    if 'rivales' in t:
        display(pd.DataFrame([{'Rival': r['nombre'], 'd (v3 − rival)': round(r['v3']['media_d'], 4),
                               'IC 95 %': f"[{r['v3']['ic95'][0]:.4f}, {r['v3']['ic95'][1]:.4f}]",
                               'p máx. Holm 10': round(r['v3']['p_max_holm'], 4),
                               'p máx. Holm 20': round(r['v3']['p_max_holm20'], 4),
                               'δ de Cliff': round(r['v3']['cliff'], 3), 'Supera': r['v3']['supera']}
                              for r in sorted(t['rivales'], key=lambda r: -r['dice'])]).style.hide(axis='index'))
else:
    print('La v3 y su control se evalúan en test cuando estén completas las 10 semillas de cada brazo (protocolo_v3.md).')
```

La v3 se declaró en `experiments/protocolo_v3.md` antes de abrir test: la red de la U-Net a0593 con cabeza de máscara,
C1 como pérdida auxiliar y una salida que une la máscara con los componentes chicos de C2. Su control es la misma red
sin C1. El contraste principal es v3 − base_v3 en los 122 grupos y en el tercil chico, con Holm sobre los dos; se
declara a favor si el p más alto es menor que 0,05, la diferencia es de al menos 0,02 y el IC 95 % queda por encima de
cero. Es exploratoria y no reemplaza a v1.

El resultado es desfavorable para la idea. v3 queda por debajo de su control en los 122 grupos (−0,006) y más en el
tercil chico (−0,016), con los intervalos enteros bajo cero. C1 en la máscara no cambia nada medible, y la unión con
los componentes chicos de C2 resta, sobre todo en los rótulos pequeños, que eran su objetivo. Frente a los rivales,
en su propia familia (Holm 10; la conclusión es la misma con Holm sobre 20, juntando v1 y v3), v3 supera a seis de
diez; frente a FCN, SegNet y TransUNet la diferencia es significativa pero el δ de Cliff no llega a 0,147, y frente a
la U-Net compacta no hay diferencia. Como el control rinde igual o mejor, esa ventaja viene de la red a0593 y no de
C1 ni de C2.

## Localización por objeto (exploratorio)

El Dice premia el traslape de píxeles; un sistema que después recorta y lee el rótulo necesita, más bien, encontrar
cada rótulo y entregar un recorte que lo contenga. Este análisis mide eso. Se declaró en
`test_final/declaracion_localizacion.md` y se commiteó antes de calcular nada; es posterior a ver test en Dice, así
que es exploratorio y no cambia ningún veredicto.

- **Objeto:** cada componente conexo de la etiqueta. Un candidato acierta si su IoU de máscara con un objeto es al
  menos 0,25 (emparejamiento uno a uno, húngaro).
- **P1, RLR@90:** fracción de objetos de los que algún recorte del modelo (caja del candidato ampliada en un margen
  m, de no más de la mitad de la imagen) contiene al menos el 90 % del área. **P2:** recall por objeto.
- **Precisión y FP por imagen** acompañan a P1 y P2: un modelo solo tiene *ventaja operacional* si gana en P1 o P2
  sin perder precisión ni sumar falsos positivos.
- Lo único que se eligió fue el margen m\*, en validación y con la semilla 11 de cada modelo.

```{code-cell} python3
:tags: [hide-input]
L = json.loads(Path('../data/localizacion_test.json').read_text(encoding='utf-8'))
print(f"m* = {L['m_estrella']} (RLR@90 media en validación por margen: "
      + ", ".join(f"{m}: {v:.3f}" for m, v in L['rlr90_val_media_por_m'].items()) + ")")
D = L['descriptivo']['todos']
display(pd.DataFrame([{'Modelo': L['nombres'][k], 'P1 RLR@90': round(d['P1_rlr90'], 3),
                       'P2 recall': round(d['P2_recall_m025'], 3), 'Precisión': round(d['precision_m025'], 3),
                       'FP por imagen': round(d['fp_por_imagen'], 2), 'F2': round(d['F2_m025'], 3)}
                      for k, d in sorted(D.items(), key=lambda x: -x[1]['P1_rlr90'])]).style.hide(axis='index'))
for z, nz in (('todos', '122 grupos'), ('tercil_chico', 'tercil chico')):
    C = L['contrastes'][z]
    for fam, foco in (('v1_vs_rivales', 'v1'), ('v3_vs_rivales', 'v3')):
        gana = [L['nombres'][k] for k, c in C[fam].items() if c['ventaja_operacional']]
        pierde = [L['nombres'][k] for k, c in C[fam].items() if c['rival_con_ventaja']]
        print(f"{nz}: {foco} con ventaja operacional sobre {', '.join(gana) or 'ninguno'}; "
              f"rivales con ventaja sobre {foco}: {', '.join(pierde) or 'ninguno'}")
    for n in ('v1_menos_base', 'v3_menos_base_v3'):
        c = C[n]
        print(f"  {n}: d P1 {c['P1_rlr90']['media_d']:+.3f} [{c['P1_rlr90']['ic95'][0]:+.3f}, {c['P1_rlr90']['ic95'][1]:+.3f}]; "
              f"ventaja: {c['ventaja_operacional']}")
```

La lectura cambia de forma, no de fondo. Las redes de la familia DBNet (v1, su base, t4 y base_t4) son las más
conservadoras: la mayor precisión y los menos falsos positivos (unos 0,15 por imagen), a cambio de menos recall que las
compactas, que encuentran más rótulos (RLR@90 cercana a 0,97) con casi un falso positivo por imagen. Con la regla
declarada, v1 tiene ventaja operacional sobre cuatro rivales en los 122 grupos (DeepLabv3+, U-Net++, PIDNet-S y
SegNeXt-T: más recall, más precisión y menos falsos positivos), ninguna en el tercil chico, y ningún rival la tiene
sobre ella, porque los que encuentran más rótulos lo pagan en falsos positivos. Pero v1 no se distingue de su base,
así que ese perfil viene de la representación de DBNet y no de C1 ni de C2. La v3 tiene ventaja sobre SegNeXt-T,
SegFormer-B0 y VM-UNet, y tampoco se distingue de su control. Ninguna pieza propuesta mejora la localización.

## Lectura

La idea completa no mejora a la base en los rótulos pequeños, que era su objetivo, y cuesta algo de Dice en el
conjunto. La ablación localiza la causa: la cabeza auxiliar C1 perjudica, mientras que la expansión consistente C2
aporta y lo hace sobre todo en los rótulos pequeños. Para el trabajo futuro, C2 es la pieza que vale conservar.
