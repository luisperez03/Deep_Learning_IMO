(sec-robustez)=
# Robustez, eficiencia y calidad (Cuadro 5)

Estudios declarados en `experiments/protocolo.md`, §10, y su estado al cierre. Los no realizados se declaran en
{ref}`sec-limitaciones`; ninguno se sustituyó por una medición sobre test.

```{list-table} Cuadro 5: estudios de robustez y su estado al cierre
:header-rows: 1
:name: tab-cuadro5

* - Estudio
  - Qué se hace
  - Estado
  - Fuente de los resultados
* - Estabilidad por semilla
  - Dispersión entre semillas e intervalos de confianza
  - Parcial: DE e IC por semilla del original, su base y los rivales; sin Kruskal-Wallis entre semillas
  - `data/avance_colab.json`, `data/tabla_maestra.csv`, {ref}`sec-avance-colab`
* - Perturbaciones
  - Ruido, desenfoque, brillo y oclusión en 3 niveles, por inferencia
  - No realizado
  - —
* - Eficiencia y Pareto
  - Parámetros, FLOPs, latencia en CPU y GPU, memoria pico, horas de entrenamiento
  - Parcial: rivales medidos en el E2; del original, parámetros (17 más que la U-Net compacta), tamaño ONNX (0,48 MB)
    y latencia en CPU (mediana 0,64 s por imagen con el posproceso C2); sin FLOPs ni memoria pico
  - `data/tabla_maestra.csv`, {ref}`sec-exportacion`
* - Calibración
  - ECE, Brier, pendiente e intercepto, antes y después de temperature scaling
  - No realizado (tampoco en el E2)
  - —
* - Sensibilidad a $g_0$
  - $g_0\in\{2, 8\}$ px, 3 semillas, en validación, exploratorio
  - No realizado
  - —
* - Curva de aprendizaje
  - Original y su base, 25 % y 50 % de los grupos, 3 semillas
  - No realizado
  - —
* - Cambio de distribución
  - Sin conjunto externo
  - No se hace (declarado en el protocolo)
  - `experiments/estandar.md`
* - Análisis de errores
  - Por área de la región y número de rótulos
  - Hecho por área: tercil de rótulos pequeños en test para el original, v3 y los rivales; sin desglose por número de
    rótulos
  - {ref}`sec-test-original`, `data/dice_por_area.csv`
* - Interpretabilidad
  - Grad-CAM y prueba de borrado, original frente al mejor rival
  - No realizado
  - —
```

El original no entrega probabilidad por píxel de la región completa ($P$ es del núcleo), de modo que una calibración
comparable con los rivales no es directa; no se midió. La energía solo se estima (horas por potencia máxima del
acelerador; {ref}`sec-reproducibilidad`).
