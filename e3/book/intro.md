# Resumen: UNet-AT y benchmark de rótulos HAZMAT

**Autores:** Daniel Carbonó Domínguez y Luis Pérez. **Curso:** Deep Learning, Maestría en Estadística Aplicada,
Universidad del Norte. **Profesor:** Lihki Rubio.

**Estado al 30 de noviembre de 2026: cierre.** La campaña de entrenamiento está completa (120 de 120 corridas
verificadas en validación) y el test se evaluó una sola vez para el original, la enmienda v3 y los diez rivales. Las
cifras históricas del benchmark proceden de `data/tabla_maestra.csv`.

**Problema.** Segmentación binaria de rótulos de mercancías peligrosas en fotografías (HAZMAT-13
{cite:p}`sharifi2021hazmat`), con un benchmark de diez redes entrenadas desde cero y un modelo original, UNet-AT.

**Método.** UNet-AT transfiere a esta tarea la representación de núcleo encogido y binarización diferenciable de
DBNet {cite:p}`liao2020dbnet` sobre la U-Net compacta del benchmark, con dos reglas propias: encogimiento atenuado por
grosor (C1) y expansión consistente en inferencia (C2). El argumento de inversión en polígonos convexos se presenta con sus supuestos en {ref}`sec-teorema`; no tuvo revisión formal independiente, y la revisión de novedad se limitó a bases abiertas ({ref}`sec-limitaciones`).

**Resultados.** En la evaluación única de test, UNet-AT obtiene un Dice por grupo de 0,8020 frente a 0,8232 de su
base: la hipótesis preregistrada queda refutada y UNet-AT no supera a ninguno de los diez rivales (cinco son
significativamente mejores). La ablación muestra que la expansión consistente C2 aporta (+0,022) y que la cabeza
auxiliar C1 resta (−0,028). La enmienda v3, exploratoria, alcanza 0,8867 y supera a seis de los diez rivales, pero no a
su control sin C1 (0,8928). Un análisis exploratorio de localización por objeto muestra que la familia DBNet comete
muchos menos falsos positivos que los rivales; ese perfil viene de la representación DBNet, no de C1 ni C2
({ref}`sec-test-original`, {ref}`sec-discusion`).

**Alcance y límites.** No hay evaluación en tres conjuntos adicionales, diez semillas no alcanzan la potencia de 0,90
en la mayoría de los contrastes y el original no supera a los rivales: los requisitos 2, 3, 4 y 6 del estándar del
E3 no se cumplen. Las limitaciones completas están en {ref}`sec-limitaciones`.

```{tableofcontents}
```
