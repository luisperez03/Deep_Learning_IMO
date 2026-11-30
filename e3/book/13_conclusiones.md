(sec-conclusiones)=
# Conclusiones del estado verificado

```{admonition} Actualización del 30 de noviembre: campaña completa y test del original
:class: note
La campaña quedó completa: 120 de 120 corridas verificadas en validación ({ref}`sec-avance-colab`). El original se
evaluó una sola vez en test: la hipótesis queda refutada y la ablación muestra que C2 aporta y C1 resta
({ref}`sec-test-original`). Contra los diez rivales, también evaluados una sola vez en test, UNet-AT no supera a ninguno y cinco son significativamente mejores.
```


El benchmark E2 proporciona una referencia reproducible de diez redes. El mayor Dice puntual corresponde a una arquitectura considerablemente más grande que la FCN histórica. Esto justifica estudiar conjuntamente segmentación, dispersión, tamaño y costo de inferencia, sin confundir orden de medias con superioridad.

Se recuperaron y verificaron quince checkpoints de las compactas a0498. FCN y U-Net superaron la comprobación ONNX en validación; SegNet conserva un respaldo TorchScript verificado. El tablero local compara diez redes sobre los 218 casos de test y distingue resultados históricos, artefactos seleccionados y predicciones pendientes.

La discrepancia geométrica se reprodujo y se explicó por la versión de rasterización de OpenCV, sin relajar la tolerancia. Esto resuelve un problema de reproducibilidad de la implementación; no prueba eficacia del mecanismo ni novedad.

Las diez semillas de UNet-AT arrojan Dice medio de validación 0,7862, frente a 0,8077 de la base, y en la evaluación única de test 0,8020 frente a 0,8232. La hipótesis preregistrada queda refutada: no mejora el tercil de rótulos pequeños ni se sostiene la no inferioridad en el conjunto. La ablación muestra que la expansión consistente C2 aporta, sobre todo en rótulos pequeños, y que la cabeza auxiliar C1 resta. Contra los diez rivales no supera a ninguno: cinco son significativamente mejores y frente a los otros cinco no hay diferencia que cumpla el criterio. La enmienda v3, exploratoria, supera a seis de los diez rivales, pero no a su control sin C1: su ventaja viene de la red base, no de las piezas propuestas. Tampoco están acreditados los tres conjuntos adicionales, la potencia requerida ni la revisión independiente de novedad y demostración. El libro no declara superioridad del original ni cumplimiento completo del E3 a partir de pruebas técnicas. 

En síntesis, UNet-AT no superó a su arquitectura base ni a los rivales en el Dice por grupo, la métrica
preregistrada, y la hipótesis quedó refutada. La ablación identificó la expansión consistente C2 como el único
componente que aporta, sobre todo en rótulos pequeños, y la cabeza auxiliar C1 como perjudicial. Un análisis
exploratorio de localización por objeto mostró que la familia DBNet, incluida UNet-AT, comete muchos menos falsos
positivos que los rivales a costa de algo menos de recall; ese perfil proviene de la representación de DBNet y no de
los componentes propuestos. C2 queda como la línea que merece continuar ({ref}`sec-discusion`).
