# Enmienda del protocolo del E3: UNet-AT v3 y base con la receta t4

> **Trazabilidad.** Declarada el 2026-11-29, **antes de abrir test para cualquier modelo del E3** y antes de entrenar
> la v3. Se congela con la etiqueta `e3-protocolo-v3` del repositorio de estudio, que registra el commit de esta rama
> (`e3-cierre`) con el código. Fila 6 de `design_log.md`.
>
> **Motivo.** El diagnóstico en validación (`maestria/deep_learning/entregable_3/mejora_original/plan.md` del repo
> de estudio) mostró que UNet-AT v1 pierde contra su base por tres razones:
> - lo que la red aprende con los núcleos C1 en regiones medianas y grandes;
> - poca capacidad (16-32-64 frente a las compactas de 64 canales);
> - un entrenamiento corto.
>
> C2 sí funciona. La v3 conserva C1 y C2 donde ayudan y deja la máscara completa a una red con la capacidad de las
> rivales.
>
> **Lo que esta enmienda no cambia:** v1 sigue siendo el modelo preregistrado. Su test se evalúa una sola vez y se
> reporta pase lo que pase. Tampoco cambian las particiones, las métricas, la familia de rivales ni sus resultados.

## 1. Brazos nuevos

| Brazo | Qué es | Semillas | Código |
|---|---|---|---|
| `unetat_dbnet_t4` | La base DBNet de v1 (16-32-64, regla de DBNet) con la **receta exacta de t4** (`config/t4.json`): lr 0,00119, hasta 50 épocas, paciencia 10, mínimo 15, ReduceLROnPlateau (factor 0,5, paciencia 4, lr mínimo 1e-5) | las 10 del protocolo | `training/entrenar_t4.py --variante dbnet --config config/t4.json` (copia sin cambios del script de t4, SHA-256 `5e112aa8…`) |
| `unet3_v3` | **UNet-AT v3**, `src/modelo_v3.py` | las 10 | `training/entrenar_v3.py --brazo v3` |
| `unet3_control` | La misma red de v3 sin la pérdida auxiliar C1 | las 10 | `training/entrenar_v3.py --brazo control` |

**t4.** Es la UNet-AT v1 entrenada con la receta t4, de majol0424 (`e3_trabajo/hpo_final_adaptativo_20261129`). Ya
está corrida y se reporta como **exploratoria**: su receta se eligió mirando validación con la semilla 11. La base t4
existe solo para comparar el mecanismo con el mismo presupuesto.

## 2. UNet-AT v3, fijada antes de entrenar

Una sola variante, sin pruebas previas en datos reales. Todo lo de abajo está en `src/modelo_v3.py` y
`training/entrenar_v3.py`.

- **Red:** la U-Net a0593 de la búsqueda de arquitectura del E2: anchos (64, 256, 256), dropout 0,2 en el nivel 3,
  3.948.033 parámetros. Fue la de mayor Dice medio de su fase 2 (0,882).
  - Se crea primero, así que con la misma semilla tiene los mismos pesos iniciales que la U-Net a0593 del E2
    (comprobado).
  - Encima lleva tres cabezas 1x1: la de máscara con sigmoide, que es la de la red, y las cabezas P y T de DBNet.
    En total, 3.948.163 parámetros.
- **Pérdida:** L = Lmask + 0,1 · Ldb.
  - Lmask es la del E2: 0,5 BCE + 0,5 Dice suave por imagen.
  - Ldb = 5 Ls + 10 Lt + Lb, con las etiquetas C1 (g0 = 4).
  - El 0,1 sale de las escalas iniciales (Ldb ≈ 4,4 y Lmask ≈ 0,8). No se ajusta.
- **Receta:** la de la U-Net a0593 como rival.
  - Adam, lr 3e-4, wd 0, lote 2, 30 épocas, paciencia 5, mismo orden de lotes.
  - Sin scheduler ni épocas extra.
- **Selección del checkpoint:** Dice medio por grupo en validación de la **máscara** (sigmoide ≥ 0,5), igual que los
  rivales. C2 no interviene en la selección.
- **Salida del modelo (la que se evalúa):**
  - la máscara, unida a los componentes del posproceso C2 congelado de v1 (sobre P) con área < 719 px;
  - 719 px es la mediana del área de región en train, un corte que ya estaba en el protocolo, §4;
  - el posproceso C2 usa umbral 0,3, área mínima 9 px, puntaje 0,5, g0 = 4 y expansión consistente en inglete.
- **Control:** la misma red, receta y semillas con λ = 0. Su salida es la máscara.
- **Salida secundaria:** la máscara sola de v3, que mide cuánto aporta la unión con C2.

## 3. Regla de decisión, escrita antes de entrenar

1. **Nada de validación elige entre variantes.**
   - La v3 es única.
   - La validación solo elige el checkpoint de cada corrida, con la regla de arriba.
   - El área de 719 px, λ = 0,1 y el posproceso no se tocan después de ver resultados.
2. **Test, una sola lectura por brazo**, después de que las 10 semillas de los tres brazos estén completas y
   verificadas.
   - La lectura de test de v1, t4 y los rivales puede hacerse antes. No afecta a la v3, porque esta ya quedó fijada
     aquí sin haber visto test.
3. **Mecanismo, contraste principal de la enmienda:** `unet3_v3` − `unet3_control`.
   - Se mide en el Dice por grupo de test, en todos los grupos y en el tercil chico.
   - Usa las tres pruebas del §5 (Wilcoxon, bootstrap pareado por grupos, t), con α = 0,05 y Holm sobre los dos
     contrastes.
   - Se declara a favor si el p más alto es menor que 0,05, la diferencia es de al menos δ = 0,02 y el IC 95 % queda
     por encima de 0.
   - Secundario: `unet3_v3` − `unet3_v3_mascara`, que mide el aporte de C2 en inferencia.
4. **Mecanismo con igual presupuesto en el esqueleto de v1:** t4 − `unetat_dbnet_t4`, con las mismas pruebas, en
   todos los grupos y en el tercil chico (H1a y H1b del §6 con la receta t4).
5. **Frente a los rivales:** `unet3_v3` contra los 10 de la familia, con los criterios del §5 (Holm m = 10, δ = 0,02,
   |δ de Cliff| ≥ 0,147, IC por encima de 0).
   - Es una **segunda familia, declarada después de ver validación** de v1. Se reporta también con Holm sobre las 20
     comparaciones (v1 y v3).
   - La v3 usa la receta de la U-Net rival y la misma regla de checkpoint. Lo único que le da ventaja de diseño es
     haber visto el diagnóstico de v1 en validación, y se declara.
6. **Si no se completan las 10 semillas de un brazo para el cierre:** ese brazo no se evalúa en test y se reporta
   como no completado, con lo que haya en validación. No se reduce la regla. La exclusión de una corrida sigue el
   §3: pérdida no finita o sin checkpoint válido.
7. **Nd** (variantes de diseño evaluadas) pasa de 5 a 6.

## 4. Salidas por corrida

- `config.json`, `history.json`, `result.json` y el mejor checkpoint.
- El Dice por imagen en validación con el formato de `evaluacion_validacion`:
  - v3: `unet3_v3_s<semilla>.csv` y `unet3_v3_mascara_s<semilla>.csv`;
  - control: `unet3_control_s<semilla>.csv`;
  - base t4: `unetat_dbnet_t4_s<semilla>.csv`, con `training/csv_validacion.py`.

## 5. Humo en CPU (2026-11-29, env_e2, 8 imágenes)

- `entrenar_v3.py` con los dos brazos, 2 épocas: escribe todas las salidas.
- `entrenar_t4.py --variante dbnet` con `config/t4.json`, 2 épocas, más `csv_validacion.py`: escribe el CSV.
- La unión con C2 agrega un núcleo chico que la máscara no veía (caso sintético).
- Los pesos iniciales de la red de v3 son iguales a los de `UNetBusqueda` a0593 con la misma semilla.
