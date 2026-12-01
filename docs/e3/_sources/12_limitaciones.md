(sec-limitaciones)=
# Limitaciones

El estándar del E3 se escribió y congeló antes de las corridas (etiqueta `e3-protocolo-v2`, verificada en CI por
`experiments/verificar_congelamiento.py`); se reproduce abajo sin cambios. Frente a él, el resultado final es:

| Requisito del enunciado | Estado al cierre |
|---|---|
| 1. Propiedad demostrada con supuestos y verificación numérica | Cumplido: teorema de inversión exacta y pruebas numéricas ({ref}`sec-teorema`); sin revisión formal independiente |
| 2. Tres conjuntos de datos adicionales | No cumplido: no se corrieron |
| 3. Superioridad frente a los diez rivales con Holm y tres pruebas | No cumplido: UNet-AT no supera a ninguno; cinco son mejores ({ref}`sec-test-original`) |
| 4. Mejor en al menos 2 de 3 conjuntos adicionales | No cumplido: depende del punto 2 |
| 5. Adecuación y robustez a la prueba elegida | Adecuación cumplida (supera a la máscara vacía y a la mayoritaria, Dice 0; `experiments/adecuacion_trivial.py`); la robustez a la prueba se cumple por construcción: cada contraste decide con el p máximo de las tres pruebas tras Holm |
| 6. Potencia de 0,90 y al menos 10 semillas | No cumplido: 10 semillas en todos los modelos, pero con la varianza de validación 9 de los 10 contrastes necesitan más (7 de 10 con la de test; `experiments/potencia_e3.json`) |

Como estaba declarado de antemano, R3 no queda demostrada y el tope de nota es 4,0. El texto congelado dice "7 de los
10 contrastes" en el punto 6: ese número corresponde a la tabla de test; con la de validación, que es la que da el
rango de 10 a 48 semillas que cita el mismo párrafo, son 9.

```{include} ../experiments/estandar.md
:start-line: 6
```

## Otras limitaciones

- **Test observado.** Los rivales se evaluaron en test en el E1 y el E2. En el E3 el test se evaluó una sola vez para
  el original, v3 y los rivales, y el comparador visual se habilitó después; ninguna decisión se tomó con test.
- **Test agotado**: cualquier variante nueva necesita datos de test sin usar.
- **Un solo conjunto de datos** (HAZMAT-13, licencia MIT; `data/DATA_STATEMENT.md`).
- **Sin metadatos de adquisición**: la agrupación por similitud perceptual no sustituye la independencia por escena.
- **Supuestos del teorema** violados por los datos reales (píxeles, no convexidad, errores de la red;
  {ref}`sec-teorema`), y demostración sin revisión formal independiente.
- **Novedad acotada a fuentes abiertas**: no se ejecutaron las búsquedas en Scopus, Web of Science e IEEE Xplore ni la
  verificación por un tercero ({ref}`sec-novedad`).
- **Procedencia incompleta del E2**: la equivalencia con el `etiquetas.py` histórico no se pudo comprobar porque el
  archivo no se recuperó ({ref}`sec-trazabilidad`).
- **Estudios de robustez no realizados**: perturbaciones, calibración, sensibilidad a $g_0$, curva de aprendizaje,
  interpretabilidad y escalamiento de tiempo y memoria con la resolución ({ref}`sec-robustez`).
- **Reproducción independiente parcial**: las cifras publicadas se regeneran desde sus fuentes sin GPU
  ({ref}`sec-anexo-reproduccion`), pero nadie ajeno al diseño reconstruyó el contenedor ni repitió los
  entrenamientos, y no se verificó el determinismo con dos corridas de igual semilla ({ref}`sec-reproducibilidad`).
- **Asimetría de esfuerzo de diseño** del original frente a los rivales (`design_log.md`).
- **Energía solo estimada** como cota superior y sobre parte de la campaña ({ref}`sec-reproducibilidad`).
- **Localización por objeto exploratoria**: se definió después de ver test en Dice; describe, no decide.
- **Sin punto de operación común**: cada modelo se comparó con su propio umbral, así que precisión y recall no están
  igualados entre modelos.
