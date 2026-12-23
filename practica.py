"""Herramientas para resolver las prácticas en Jupyter sin cargar las redes."""
import csv
import json
from pathlib import Path
from IPython.display import Image, Markdown, display

DATOS = Path(__file__).resolve().parent / 'datos'
CLAVES = json.loads((DATOS / 'respuestas.json').read_text(encoding='utf8'))


def comprobar(numero, eleccion, respuestas):
    """Conservar el último intento de cada decisión en la memoria del cuaderno."""
    pregunta = CLAVES[numero]
    letra = str(eleccion).strip().upper()
    if letra not in ('A', 'B', 'C'):
        respuestas.pop(numero, None)
        print('Escribe A, B o C entre las comillas y ejecuta la celda con Mayús + Intro.')
        return
    respuestas[numero] = letra
    if letra == pregunta['correcta']:
        print('¡Correcto!', pregunta['motivo'])
    else:
        print('Revisa tu elección.', pregunta['pistas'][letra], 'Puedes volver a intentarlo.')


def justificar(texto, respuestas, *, epoca=None, historial=None):
    """Comprobar el formato y dejar el razonamiento para revisión humana."""
    respuestas.pop('justificacion', None)
    if historial is not None:
        opciones = [int(fila['epoca']) for fila in historial]
        if type(epoca) is not int or epoca not in opciones:
            print('Elige una época de la tabla:', ', '.join(map(str, opciones)))
            return
    if not isinstance(texto, str) or sum(any(c.isalpha() for c in palabra)
                                        for palabra in texto.split()) < 4:
        print('Pendiente: explica tu decisión en una frase con tus propias palabras.')
        return
    respuestas['justificacion'] = texto.strip()
    if historial is not None:
        fila = next(f for f in historial if int(f['epoca']) == epoca)
        print(f"Época elegida: {epoca} · Dice de validación: {float(fila['dice']):.4f}")
    print('Justificación escrita. Comprueba los criterios y guarda el cuaderno.')


def resumen(cuaderno, respuestas, *, requiere_texto=False):
    claves = [k for k in CLAVES if k.startswith(f'{cuaderno}.')]
    pendientes = [k for k in claves if k not in respuestas]
    revisar = [k for k in claves if k in respuestas and respuestas[k] != CLAVES[k]['correcta']]
    bien = len(claves) - len(pendientes) - len(revisar)
    if requiere_texto:
        if respuestas.get('justificacion'):
            print('Justificación escrita. El tutor revisará tu razonamiento.')
        else:
            print('Pendiente: elige y justifica tu decisión en la actividad escrita.')
        if not pendientes and not revisar:
            print(f'Decisiones correctas: {bien} de {len(claves)}.')
            if respuestas.get('justificacion'):
                print('Actividades completadas. Guarda el cuaderno con tus respuestas.')
            return
    elif not pendientes and not revisar:
        print(f'Has razonado correctamente las {bien} decisiones. Explica una de ellas con tus palabras.')
        return
    if bien or revisar:
        print(f'Decisiones correctas: {bien} de {len(claves)}.')
    if pendientes:
        print('Por responder:', ', '.join(pendientes))
    if revisar:
        print('Para revisar:', ', '.join(revisar))


def figura(nombre, ancho=930):
    ruta = DATOS / nombre
    if not ruta.suffix:
        png = ruta.with_suffix('.png')
        jpg = ruta.with_suffix('.jpg')
        ruta = png if png.exists() else jpg
    display(Image(filename=str(ruta), width=ancho))


def leer(nombre):
    with (DATOS / (nombre + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def tabla(filas, columnas):
    """Mostrar solo las columnas que necesita la decisión y conservar los datos originales."""
    def formato(valor, decimales):
        if valor == '':
            return '—'
        if decimales is None:
            return str(valor)
        return f'{float(valor):.{decimales}f}'.replace('.', ',')
    cabecera = ' | '.join(titulo for _, titulo, _ in columnas)
    lineas = [cabecera, ' | '.join('---' for _ in columnas)]
    for fila in filas:
        lineas.append(' | '.join(formato(fila[k], d) for k, _, d in columnas))
    display(Markdown('\n'.join('| ' + linea + ' |' for linea in lineas)))
