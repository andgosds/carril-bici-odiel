# Carril bici del Odiel · Cuadernos del alumno

Mantenimiento quiere saber **cuántos metros de fisura habrá que reparar y cuánto costará**. En esta serie eliges cómo preparar las imágenes, comparar cinco redes, convertir sus marcas en metros y decidir qué información falta antes de presupuestar.

![De las fotos de entrenamiento a la revisión del carril](datos/recorrido.png)

Esta primera entrega incluye los cuadernos **00–05**. Los cuadernos 06–12 se añadirán más adelante.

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
| [04 · U-Net](04-unet.ipynb) | ¿Qué salida necesita la red y qué versión conservarías? |
| [05 · U-Net++](05-unetpp.ipynb) | ¿Cómo cambia la máscara al modificar el umbral? |

## Qué necesitas

Para leer las explicaciones, responder a las decisiones y ejecutar todas las celdas de esta entrega, conserva juntos los cuadernos, `practica.py` y la carpeta `datos/`.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Usa un kernel de Python 3 con IPython. En este modo puedes trabajar sin conexión, sin GPU y sin descargar pesos. Las respuestas se corrigen en tu equipo.

## Ejecución de los modelos

Los cuadernos 04 y 05 incluyen todo el código de carga de pesos, ajuste, métricas y aplicación al Odiel, pero en este repositorio están configurados con `EJECUTAR_MODELO = False` para que puedan ejecutarse completos con los datos incluidos. En ese modo se muestran las tablas y figuras de la ejecución de referencia. También incluyen una sección **Para profundizar** con la arquitectura explicada, un diagrama comentado y una versión reducida del modelo en PyTorch que puedes ejecutar por separado si tienes PyTorch instalado.

Para ejecutar el entrenamiento y la inferencia reales hace falta el proyecto completo del curso: `laboratorio.py`, los módulos de `ajuste_multisource/` y de `cuadernos/`, los pesos publicados, la caché de imágenes de Multi-Source y las tiras del Odiel. Esos archivos no se incluyen aquí porque ocupan varios cientos de megabytes y algunos tienen condiciones de uso pendientes de revisión. Con el proyecto completo disponible, cambia `EJECUTAR_MODELO = True` en los cuadernos 04 y 05.

Las respuestas numéricas de las actividades se refieren a la ejecución de referencia. En otro hardware pueden aparecer pequeñas diferencias. El objetivo es comprobar qué modelo mide mejor las fisuras del carril bici. Como todavía no existe una referencia local completa, las cifras del Odiel indican la longitud de posibles fisuras.

## Datos y créditos

- Chaudhry Abu Bakar Imran y Flavia-Ioana Patrascu, [Multi-Source Pavement Crack Segmentation v1.0.0](https://doi.org/10.5281/zenodo.22697998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se han seleccionado fotografías y máscaras de vuelos a 3, 6 y 10 m, adaptado su tamaño, ajustado parcialmente las redes y preparado gráficos y tablas.
- Huajun Liu y colaboradores, [CrackFormer-II](https://github.com/LouisNUST/CrackFormer-II). Se ha utilizado la versión entrenada con Crack537. Esta carpeta no incluye los pesos.
- Ortofotos del Odiel: uso interno de tutoría. Los trazos verdes en el carril son propuestas de las redes. Sigue pendiente contrastarlos con mediciones locales.
