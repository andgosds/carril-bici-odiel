# Carril bici del Odiel · Cuadernos del alumno

Mantenimiento quiere saber **cuántos metros de fisura habrá que reparar y cuánto costará**. En esta serie eliges cómo preparar las imágenes, comparar cinco redes, convertir sus marcas en metros y decidir qué información falta antes de presupuestar.

![De las fotos de entrenamiento a la revisión del carril](datos/recorrido.png)

Esta entrega incluye los cuadernos **00–06**. Puedes completar todos los ejercicios en modo lectura. En el **04** también puedes entrenar U-Net con las fotografías públicas de Multi-Source.

## Cómo participar

1. Lee la tarea y su finalidad. Elige la opción **A, B o C** que mejor encaje con los datos y el objetivo. Si dudas, abre **Necesito una pista**. Encontrarás una orientación para razonar antes de responder.
2. Escribe la letra entre las comillas de `mi_eleccion`. Por ejemplo, `mi_eleccion = "B"`. Ejecuta esa celda con **Mayús + Intro**.
3. Si necesitas revisar tu elección, recibirás una explicación sobre la opción que has elegido. Prueba otra vez. Después abre **Ver la decisión razonada** para contrastar tu respuesta con la decisión adoptada en el proyecto.
4. Responde mentalmente a las preguntas breves antes de abrir **Ver respuesta**. Al terminar, ejecuta el resumen para revisar las decisiones pendientes.

Guarda el cuaderno para conservar tus letras. Al abrirlo de nuevo, puedes ejecutar todas las celdas para reconstruir el recuento. Si lo lees sin ejecutar Python, anota tus elecciones y usa los desplegables. Los resultados y las figuras ya están incluidos.

## Cuadernos disponibles

### Del encargo a las imágenes

| Cuaderno | Decisión principal |
|---|---|
| [00 · Planteamiento del problema](00-planteamiento-del-problema.ipynb) | ¿Qué debemos medir para estimar una reparación y qué cubre el estudio? |
| [01 · Ortofotos y escala](01-ortofotos.ipynb) | ¿Cómo se convierten píxeles en metros y cómo se lleva una fisura al mapa? |
| [02 · Preparación del carril](02-preparacion-del-carril.ipynb) | ¿Cómo trazamos los bordes del carril y separamos las imágenes para evaluar la red? |
| [03 · Visión clásica](03-baseline-vision-clasica.ipynb) | ¿Qué líneas destaca Black-Hat y cómo comprobamos si son fisuras? |

### Ajuste fino con fotografías y máscaras reales de Multi-Source

| Cuaderno | Decisión principal |
|---|---|
| [04 · U-Net](04-unet.ipynb) | ¿Cómo calculamos Dice, IoU, precisión y exhaustividad? ¿Cómo se ajustan los pesos de U-Net? |
| [05 · U-Net++](05-unetpp.ipynb) | ¿Cómo cambia la máscara al modificar el umbral? |
| [06 · DeepLabV3+](06-deeplabv3plus.ipynb) | ¿Cómo ayuda el contexto a distinguir una sombra de una fisura? |

## Qué necesitas

Para leer las explicaciones, responder a las decisiones y ejecutar todas las celdas de esta entrega, conserva juntos los cuadernos, `practica.py` y la carpeta `datos/`.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Usa un kernel de Python 3.11 o posterior con IPython. En este modo puedes trabajar sin conexión, sin GPU y sin descargar pesos. Las respuestas se corrigen en tu equipo.

## Entrenar U-Net en el 04

El [cuaderno 04](04-unet.ipynb) incluye la definición de U-Net, la lectura de fotos y máscaras, la selección de capas, el cálculo de la pérdida, el bucle de entrenamiento, la validación y el guardado. Para calcular las métricas del ejemplo de 15 píxeles basta con Python.

1. Para el ajuste real, instala [PyTorch](https://pytorch.org/get-started/locally/) en el mismo entorno que Jupyter y ejecuta `python -m pip install numpy pillow matplotlib`. Se puede usar CPU o una GPU con CUDA.
2. Desde [Multi-Source en Zenodo](https://zenodo.org/records/22697998), descarga `03_uav_low_3_10m.zip`, `splits.zip` y `models.zip`. Reserva unos 6 GB para los archivos y su extracción. Descomprime los tres en `multisource/` junto al cuaderno. Comprueba que tienes estas rutas:

   ```text
   multisource/
   ├── models/unet_best_by_val_dice.pt
   ├── splits/final_split_all_groups.csv
   ├── uav_3_Meter/     (Images/ y Masks/)
   ├── uav_6_Meter/     (Images/ y Masks/)
   └── uav_10_Meter/    (Images/ y Masks/)
   ```

3. En el 04 cambia `EJECUTAR_MODELO = False` a `True`, reinicia el kernel y ejecuta el cuaderno en orden. Compara la época 0 con las dos épocas de ajuste. Cada ejecución reemplaza los resultados de `mis-resultados/`: `pesos/unet_uav.pt` contiene solo los pesos modificables, `unet_epocas.csv` resume el ajuste y `unet_umbrales.csv` detalla la validación. Los pesos iniciales se conservan.

Las imágenes de entrenamiento y validación proceden de Multi-Source. En el 04, las cifras del **Odiel** proceden de la ejecución de referencia del curso. Volver a medir los ocho tramos o entrenar las redes de los cuadernos **05 y 06** requiere el proyecto completo del curso. Para esos dos cuadernos mantén `EJECUTAR_MODELO = False` en esta edición. Los ejemplos opcionales de arquitectura permiten experimentar con PyTorch sin los datos de entrenamiento.

Las respuestas numéricas se refieren a los resultados de referencia. Puede haber pequeñas diferencias al cambiar de equipo. En el Odiel seguimos pendientes de contrastar las detecciones con mediciones de campo.

## Datos y créditos

- Chaudhry Abu Bakar Imran y Flavia-Ioana Patrascu, [Multi-Source Pavement Crack Segmentation v1.0.0](https://doi.org/10.5281/zenodo.22697998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se han seleccionado fotografías y máscaras de vuelos a 3, 6 y 10 m, adaptado su tamaño, ajustado parcialmente las redes y preparado gráficos y tablas.
- Huajun Liu y colaboradores, [CrackFormer-II](https://github.com/LouisNUST/CrackFormer-II). Se ha utilizado la versión entrenada con Crack537. Esta carpeta no incluye los pesos.
- Ortofotos del Odiel: uso interno de tutoría. Los trazos verdes en el carril son propuestas de las redes. Sigue pendiente contrastarlos con mediciones locales.
