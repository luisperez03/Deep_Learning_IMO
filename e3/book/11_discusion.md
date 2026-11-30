(sec-discusion)=
# Discusión

## Lectura del benchmark histórico

TransUNet presenta el mayor Dice medio de validación del E2 (0,8532) y un Dice de test de 0,8626. La FCN histórica alcanza 0,8535 en test con 72.145 parámetros, frente a 105.322.001 de TransUNet. La diferencia de medias es 0,0091. Esto ilustra el compromiso entre desempeño y tamaño, pero no demuestra equivalencia ni superioridad estadística. Los intervalos por grupos y la dispersión entre semillas se informan en {ref}`sec-resultados`.

La selección posterior de a0498 cambia la configuración de las compactas. La eficiencia y las métricas históricas no se trasladan automáticamente a esos artefactos. La media de una configuración, el resultado de una semilla representativa y el Dice de una imagen cumplen funciones distintas.

## Tamaño del objeto y motivación del mecanismo

En `data/limitacion_area.csv`, las diez redes tienen una diferencia puntual positiva entre el tercil grande y el pequeño en validación, de 0,0528 a 0,1198 de Dice. Sin embargo, el intervalo del 95 % de esa diferencia excluye cero solo en cinco redes. El patrón motiva examinar el tamaño del objeto, sin convertirlo en una pérdida estadísticamente establecida para todas las arquitecturas ni atribuirlo exclusivamente al borde.

UNet-AT propone conservar núcleos de objetos delgados y reconstruir las regiones mediante expansión consistente. Las pruebas geométricas verifican casos sintéticos y la implementación bajo una versión fijada de OpenCV. No permiten concluir que la red entrenada mejore en fotografías ni que supere a los rivales.

## Lecciones de integración

La discrepancia entre OpenCV 4.10 y 4.11 mostró que la rasterización afecta la comparación aun sin cambiar pesos ni geometría. Registrar la versión en la identidad del entrenamiento evita mezclar entornos al reanudar. SegNet muestra además que coincidencia de máscaras y paridad de probabilidades no son equivalentes: la exportación ONNX falló el segundo criterio.

El tablero permite inspeccionar fallos sobre una misma fotografía para todas las redes disponibles. Su selección aleatoria no elimina la exposición al test ni convierte ejemplos en evidencia de superioridad.

## Discusión del original

En test, UNet-AT no mejora a su base en el tercil de rótulos pequeños (d = −0,007, IC 95 % [−0,020; 0,005]) y queda
por debajo en los 122 grupos (d = −0,021, límite inferior del IC 90 % −0,029): la hipótesis queda refutada por las dos
condiciones ({ref}`sec-test-original`). La ablación separa las piezas: la cabeza auxiliar C1 resta (−0,028) y la
expansión consistente C2a suma (+0,022); C2 completa supera a OKR por 0,075 en el tercil chico. El mecanismo que se
proponía como principal (atenuar el encogimiento) es el que falla, y el secundario (expandir con la misma regla) es el
que funciona. Un intervalo que contiene el cero en H1a no prueba equivalencia: dice que una mejora de 0,02 en los
rótulos pequeños es poco compatible con los datos. El contraste contra los rivales (R3) y la evaluación adicional
siguen abiertos.
