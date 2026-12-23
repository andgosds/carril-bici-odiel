# Carril bici del Odiel · Cuadernos del alumno

Mantenimiento quiere saber **cuántos metros de fisura habrá que reparar y cuánto costará**. En esta serie eliges cómo preparar las imágenes, comparar cinco redes, convertir sus marcas en metros y decidir qué información falta antes de presupuestar.

![De las fotos de entrenamiento a la revisión del carril](datos/recorrido.png)

La serie completa incluye los **14 cuadernos del 00 al 13**. Puedes resolver todas las actividades con los datos incluidos. En los cuadernos **04–08** también puedes entrenar las cinco redes con las fotografías públicas de Multi-Source.

## Del entrenamiento a la evaluación local

**¿Con qué datos se ajustan las redes?** En los cuadernos 04–09 y 13, **ajustada** significa que hemos actualizado parte de los pesos con **352 fotos de dron y sus máscaras de Multi-Source**. Cuatro redes parten de pesos de Multi-Source; CrackFormer-II parte de Crack537. La versión **original** conserva los pesos de partida (época 0).

1. **Entrenar y validar (04–08).** En el ensayo de referencia se entrenó cada red dos épocas. Con otras 77 fotos de Multi-Source se eligieron el umbral de la original y la combinación de época y umbral de la ajustada, según el Dice global. Se conservan las dos aunque la ajustada rinda peor.
2. **Comparar y aplicar (09).** Se contrastan las diez variantes en 64 fotos de prueba de Multi-Source. En los ocho tramos del Odiel se obtienen propuestas de trazos con las decisiones ya fijadas. Los metros detectados requieren comprobación.
3. **Evaluar en el Odiel (13).** Se contrastan las diez variantes con 16 recortes anotados de siete tramos. Ninguna foto ni máscara del Odiel interviene en el ajuste o la elección del umbral. La copia de U-Net++ entrenada con dos trazos de T03 en un ensayo aparte y el propio T03 quedan fuera de este piloto.

## Cómo participar

1. Lee la tarea y su finalidad. Elige la opción **A, B o C** que mejor encaje con los datos y el objetivo. Si dudas, abre **Necesito una pista**. Encontrarás una orientación para razonar antes de responder.
2. Escribe la letra entre las comillas de `mi_eleccion`. Por ejemplo, `mi_eleccion = "B"`. Ejecuta esa celda con **Mayús + Intro**.
3. Si necesitas revisar tu elección, recibirás una explicación sobre la opción que has elegido. Prueba otra vez. Después abre **Ver la decisión razonada** para contrastar tu respuesta con la decisión adoptada en el proyecto.
4. Responde mentalmente a las preguntas breves antes de abrir **Ver respuesta**.
5. Desde el **04 hasta el 13**, completa **Decisión escrita**. Escribe en `mi_justificacion` una o dos frases que expliquen tu elección con datos. En el **04–08**, elige además en `mi_epoca` una época de la tabla. El resumen comprueba que hayas escrito al menos cuatro palabras con letras y, cuando corresponda, una época válida. El tutor revisará tu razonamiento.

Ejecuta la celda de respuesta y la del resumen. Guarda el cuaderno para conservar lo escrito. Si solo quieres revisar tus respuestas, mantén `EJECUTAR_MODELO = False` para evitar repetir el entrenamiento. Si lo lees sin ejecutar Python, anota tus elecciones y usa los desplegables.

## Actualizar los cuadernos

Guarda y cierra los cuadernos abiertos en Jupyter. Desde la carpeta del repositorio, comprueba los cambios:

```sh
git status --short
```

Si estás en `main` y el comando anterior no muestra cambios, ejecuta:

```sh
git pull --ff-only origin main
python -m pip install -r requirements.txt
python -m jupyterlab
```

Si tienes respuestas o modificaciones que quieres conservar, puedes descargar una copia nueva en una carpeta vecina. Desde el repositorio anterior:

```sh
git clone https://github.com/andgosds/carril-bici-odiel.git ../odiel-actualizado
cd ../odiel-actualizado
python -m pip install -r requirements.txt
python -m jupyterlab
```

Tus respuestas se quedan en la carpeta anterior. Para entrenar en la nueva, copia también `multisource/` si ya descargaste los datos. Mantén juntos los cuadernos, `practica.py`, `modelos_uav.py`, `crackformer.py`, `inferencia_odiel.py` y `datos/`.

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
| [07 · SegFormer](07-segformer.ipynb) | ¿Qué imágenes reservamos para comprobar una mejora? |
| [08 · CrackFormer-II](08-crackformer.ipynb) | ¿Qué significa que solo se confirme una pequeña parte de las marcas? |
| [09 · Comparación y aplicación al Odiel](09-comparacion-y-carrilbici.ipynb) | ¿Qué red mide mejor la longitud de las fisuras en las imágenes de prueba? |

### De los trazos al presupuesto

| Cuaderno | Decisión principal |
|---|---|
| [10 · Medición en metros](10-medicion-en-metros.ipynb) | ¿Cómo se mide el eje de una fisura y qué efecto tienen los bordes? |
| [11 · Inventario y campo](11-inventario-y-campo.ipynb) | ¿Qué tramos revisarías primero y cómo anotarías sus fisuras? |
| [12 · Presupuesto](12-presupuesto.ipynb) | ¿Cuánto costarían el material, la mano de obra y el desplazamiento? |

El **09** compara las diez versiones de referencia en las mismas 64 fotografías de prueba y revisa sus marcas en el Odiel. Los cuadernos **10–12** usan un inventario distinto de **88,58 m de posibles fisuras** para practicar la medición, la inspección y la simulación de costes. Las longitudes están pendientes de comprobación en campo y los precios son ficticios.

### Evaluación con máscaras del propio carril

El cuaderno **[13 · Evaluación en el Odiel](13-evaluacion-odiel.ipynb)** incluye nueve recortes con trazos aparentes y siete sin fisura visible. Las [anotaciones visuales de IA](datos/odiel13/anotaciones.json) se hicieron antes de calcular las predicciones del piloto. Son provisionales y requieren revisión técnica. Puedes reconstruir las máscaras, inspeccionar los errores de cada variante, comparar umbrales y ver cómo influye la anchura del trazo. La muestra es intencionada y no representa todo el recorrido.

[Plan de evaluación](datos/odiel13/plan.json) · [Resultados de las diez variantes](datos/odiel13/resumen.csv) · [160 comparaciones por recorte](datos/odiel13/por_recorte.csv)

Con `REPETIR_INFERENCIA = False` se recalculan las métricas a partir de las predicciones incluidas, sin PyTorch. Si ya entrenaste las cinco redes con el mismo protocolo, usa `True` para evaluarlas también con tus pesos. El cuaderno escribe los CSV de cada comparación por separado en `mis-resultados/odiel13/`.

## Qué necesitas

Para leer las explicaciones, responder a las decisiones y ejecutar todas las celdas de esta entrega, conserva juntos los cuadernos, `practica.py` y la carpeta `datos/`.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab
```

Usa un kernel de Python 3.11 o posterior con IPython. En este modo puedes trabajar sin conexión, sin GPU y sin descargar pesos. Las respuestas se corrigen en tu equipo.

<a name="entrenar-en-los-cuadernos-04-a-06"></a>

## Entrenar en los cuadernos 04 a 08

El [cuaderno 04](04-unet.ipynb) explica cada paso del ajuste de U-Net. Los cuatro siguientes usan [modelos_uav.py](modelos_uav.py) para la lectura de datos y la validación. La arquitectura del 08 está en [crackformer.py](crackformer.py). En los cinco cuadernos puedes seguir en las celdas qué capas se ajustan, cómo se actualizan los pesos y qué época se conserva.

1. Para el ajuste real, instala [PyTorch](https://pytorch.org/get-started/locally/) en el mismo entorno que Jupyter y ejecuta `python -m pip install numpy pillow matplotlib`. Se puede usar CPU o una GPU con CUDA.
2. Desde [Multi-Source en Zenodo](https://zenodo.org/records/22697998), descarga `03_uav_low_3_10m.zip`, `splits.zip` y `models.zip`. Reserva unos 6 GB para los archivos y su extracción. Descomprime los tres en `multisource/` junto al cuaderno. Comprueba que tienes estas rutas:

   ```text
   multisource/
   ├── models/unet_best_by_val_dice.pt
   ├── models/unetpp_best_by_val_dice.pt
   ├── models/deeplabv3plus_best_by_val_dice.pt
   ├── models/segformer_best_by_val_dice.pt
   ├── splits/final_split_all_groups.csv
   ├── uav_3_Meter/     (Images/ y Masks/)
   ├── uav_6_Meter/     (Images/ y Masks/)
   └── uav_10_Meter/    (Images/ y Masks/)
   ```

3. Solo para entrenar en el **08**, descarga también los [pesos de CrackFormer-II entrenados con Crack537](https://drive.google.com/file/d/1A5m_rsFcwONii1fi_39jZ-HcTeLw7Rvb/view?usp=share_link) y guarda el archivo en `multisource/models/crack537.pth`. El cuaderno comprueba la huella del archivo antes de cargarlo.
4. En **Configura tu experimento**, activa el entrenamiento y elige un número entero positivo de épocas. Por ejemplo:

   ```python
   EJECUTAR_MODELO = True
   EPOCAS = 3
   ```

5. Reinicia el kernel y ejecuta todas las celdas. La época 0 evalúa los pesos originales. Con `EPOCAS = 3` obtendrás cuatro filas: 0, 1, 2 y 3. Compara el Dice de validación de la última época con el de las anteriores. ¿Con cuál te quedarías?

Cada ejecución parte de los pesos originales y reemplaza los resultados de esa red en `mis-resultados/`. Por ejemplo, en el 04, `pesos/unet_uav.pt` conserva los parámetros entrenables de la mejor época ajustada, `unet_epocas.csv` resume el ajuste y `unet_umbrales.csv` detalla la validación. Copia esos archivos antes de repetir si quieres conservarlos.

**Qué tabla usar:** para las preguntas A, B y C, usa la referencia de dos épocas. Para justificar tu elección, usa tu propia tabla si has entrenado. En modo lectura (`EJECUTAR_MODELO = False`), cambiar `EPOCAS` no modifica los resultados de referencia. En el **09**, las cifras del Odiel corresponden al ensayo del curso. Volver a medir los ocho tramos requiere el proyecto completo con las ortofotos.

**Revisar tu propia elección sin volver a entrenar.** Si ya tienes un ajuste guardado, ejecuta el cuaderno en modo lectura hasta «Decisión escrita». Justo antes de responder, inserta una celda con este código para recuperar la tabla de tu último entrenamiento. Así podrás elegir también épocas posteriores a la segunda.

```python
import csv
with open(f'mis-resultados/{clave}_epocas.csv', encoding='utf8', newline='') as archivo:
    historial = list(csv.DictReader(archivo))
tabla(historial, columnas)
```

## Datos y créditos

- Chaudhry Abu Bakar Imran y Flavia-Ioana Patrascu, [Multi-Source Pavement Crack Segmentation v1.0.0](https://doi.org/10.5281/zenodo.22697998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se han seleccionado fotografías y máscaras de vuelos a 3, 6 y 10 m, adaptado su tamaño, ajustado parcialmente las redes y preparado gráficos y tablas.
- Huajun Liu y colaboradores, [CrackFormer-II](https://github.com/LouisNUST/CrackFormer-II). Se ha utilizado la versión entrenada con Crack537. Esta carpeta no incluye los pesos.
- Ortofotos del Odiel: uso interno de tutoría. En el 09 el verde señala propuestas de la red. En el 13 se distingue entre la anotación y la coincidencia con cada predicción. Sigue pendiente la comprobación en campo.
