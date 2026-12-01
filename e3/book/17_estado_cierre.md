(sec-cierre)=
# Integración y cierre del entregable

```{admonition} Actualización del 30 de noviembre: campaña completa y test del original
:class: note
La campaña quedó completa: 120 de 120 corridas verificadas en validación ({ref}`sec-avance-colab`). El original se
evaluó una sola vez en test: la hipótesis queda refutada y la ablación muestra que C2 aporta y C1 resta
({ref}`sec-test-original`). El contraste contra los diez rivales espera su evaluación en test.
```


Este registro permite incorporar los resultados de Colab sin confundir una ejecución terminada
con una conclusión científica. Estado: 27 de noviembre de 2026.

| Componente | Evidencia disponible | Condición de cierre |
|---|---|---|
| Benchmark histórico E2 | Tabla, dispersión e intervalos de diez redes | Conservar su identificación histórica |
| Compactas a0498 | Quince pesos verificados; FCN/U-Net ONNX y SegNet TorchScript | Incorporar campaña y evaluación finales |
| Geometría del original | 21 comparaciones ampliadas; OpenCV fijado | Revisión formal y recuperación del código histórico faltante |
| Entrenamiento del original | Veinte corridas recibidas y verificadas; curvas en el capítulo siguiente | Completar evaluación final y ablaciones |
| Rivales E3 | Secuencia preparada para completar cien corridas | Verificar semillas, recetas, hashes y curvas |
| Comparación visual | Diez redes, 218 casos por red; manifiestos verificados | Integrar VM-UNet |
| Estadística, ablación y robustez | Protocolo y capítulos preparados | Incorporar resultados, efectos, intervalos y supuestos |
| Reproducibilidad | Fuentes locales, registros y construcción del libro | Reproducción independiente y versión pública identificable |
| Evaluación adicional y novedad | Requisitos y limitaciones documentados | Ejecutar los conjuntos adicionales y completar revisión |
| Publicación | Tablero y libro locales | Verificar entrega publicada y permisos de los datos |

## Secuencia cuando llegue un paquete de Colab

1. Conservar el paquete recibido y registrar su huella. Identificar el carril, la versión y las corridas incluidas.
2. Auditar configuración, semillas, checkpoints, particiones y completitud. Una carpeta existente no acredita una corrida completa.
3. Revisar validación y la política de selección antes de incorporar una evaluación final. No ajustar recetas a partir del comparador de test.
4. Generar tablas desde los archivos auditados. Mantener diferenciadas las arquitecturas históricas y a0498.
5. Integrar artefactos de inferencia solo después de comprobar paridad. Si falla una exportación, conservar el resultado y su diagnóstico.
6. Actualizar resultados, ablación, robustez, discusión y conclusiones según la evidencia; recompilar el libro y comprobar su consistencia con el tablero.

Completar el entrenamiento original no resuelve por sí solo las evaluaciones adicionales, la potencia,
la novedad o la política final uniforme. Esas condiciones permanecen visibles hasta que exista evidencia.

## Lectura local

El libro compilado se abre desde `book/_build/html/intro.html`; su navegación no requiere el servidor
del tablero. El comparador interactivo sí requiere el servidor local en `http://[::1]:8051/modelos`.
`COMPILAR_LIBRO.cmd` selecciona el kernel local del libro. Las versiones efectivas de ese entorno
se conservan en `entorno_libro_local.freeze.txt`; no deben confundirse con las del entrenamiento en Colab.
