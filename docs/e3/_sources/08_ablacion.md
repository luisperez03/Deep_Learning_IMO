(sec-ablacion)=
# Ablación

La ablación es factorial completa 2³ sobre C1, C2a y C2b (`diseno.md` §5.1): ocho variantes, de las cuales solo dos se
entrenan (`dbnet` y `dbnet_at`); las otras seis salen de los checkpoints cambiando únicamente la inferencia
(`experiments/protocolo.md`, §8). No cambia ni parámetros ni FLOPs, así que no aplica control de capacidad.

**Diseño de las pruebas.** Cada variante contra el modelo completo, con las tres pruebas y Holm dentro de la familia
(m = 7), en los 122 grupos y en el tercil chico (dos familias de 7). Efectos principales e interacciones con IC 95 %
bootstrap por grupos.

**Predicciones declaradas antes de correr** (se reportarán cumplidas o fallidas): casi toda la ganancia del tercil
chico viene de C1; el HD95 del tercil chico baja; la ventaja desaparece al quitar C1 y no aparece con C1 sin C2a.

```{admonition} Resultados
:class: note
La ablación se evaluó en test con los 20 checkpoints de los dos brazos (`test_final/inferencia_test_original.py`, las
nueve variantes de inferencia). Tablas, efectos y el contraste de cada predicción declarada: {ref}`sec-test-original`.
```
