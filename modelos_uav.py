"""Capas, lectura de Multi-Source y validación de los cuadernos 05 a 08.

El bucle que actualiza los pesos se encuentra en cada cuaderno. Las métricas
y el formato de los pares siguen el ejemplo paso a paso del cuaderno 04.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def huella(ruta):
    with ruta.open('rb') as archivo:
        return hashlib.file_digest(archivo, 'sha256').hexdigest()


def cargar_datos():
    """Leer únicamente entrenamiento y validación a 512 × 512."""
    datos = Path('multisource')
    particiones = datos / 'splits/final_split_all_groups.csv'
    if not particiones.is_file():
        raise FileNotFoundError('Prepara multisource/ como indica el README o usa EJECUTAR_MODELO = False.')
    if huella(particiones) != '7ab53471f4cc7a496e8b8d8fb593df6c96adb0dbb25f9cddda98d0f3b002b079':
        raise ValueError('Comprueba el CSV de particiones de Multi-Source.')
    alturas = {'uav_3_Meter': 3, 'uav_6_Meter': 6, 'uav_10_Meter': 10}
    with particiones.open(encoding='utf-8-sig', newline='') as archivo:
        filas = [f for f in csv.DictReader(archivo) if f['group'] in alturas]
    filas.sort(key=lambda f: (alturas[f['group']], f['image_id']))
    alturas_val = [alturas[f['group']] for f in filas if f['split'] == 'val']

    def leer_pares(grupo):
        imagenes, etiquetas = [], []
        for fila in filas:
            if fila['split'] != grupo:
                continue
            carpeta = datos / fila['group']
            nombre = fila['image_id']
            with Image.open(carpeta / 'Images' / (nombre + '.jpg')) as foto, \
                 Image.open(carpeta / 'Masks' / (nombre + '.png')) as mascara:
                assert foto.size == mascara.size
                rgb = foto.convert('RGB').resize((512, 512), Image.Resampling.BILINEAR)
                gris = mascara.convert('L').resize((512, 512), Image.Resampling.NEAREST)
                imagenes.append(np.asarray(rgb))
                etiquetas.append(np.asarray(gris) == 255)
        return np.stack(imagenes), np.stack(etiquetas)

    fotos, mascaras = leer_pares('train')
    fotos_val, mascaras_val = leer_pares('val')

    assert fotos.shape == (352, 512, 512, 3) and mascaras.shape == fotos.shape[:3]
    assert fotos_val.shape == (77, 512, 512, 3) and mascaras_val.shape == fotos_val.shape[:3]
    assert mascaras.dtype == mascaras_val.dtype == bool
    ejemplos = [alturas_val.index(h) for h in (3, 6, 10)]
    return fotos, mascaras, fotos_val, mascaras_val, ejemplos, alturas_val


def metricas(vp, fp, fn):
    return {
        'dice': 2 * vp / max(2 * vp + fp + fn, 1),
        'iou': vp / max(vp + fp + fn, 1),
        'precision': vp / max(vp + fp, 1),
        'exhaustividad': vp / max(vp + fn, 1),
    }

def preparar_lote(imagenes, dispositivo):
    # De [lote, alto, ancho, RGB] a [lote, RGB, alto, ancho], con valores entre 0 y 1.
    x = torch.as_tensor(imagenes, device=dispositivo)
    return x.permute(0, 3, 1, 2).contiguous().float() / 255

@torch.no_grad()
def validar(modelo, epoca, fotos_val, mascaras_val, ejemplos, lote):
    dispositivo = next(modelo.parameters()).device
    probabilidades = []
    for i in range(0, len(fotos_val), lote):
        x = preparar_lote(fotos_val[i:i+lote], dispositivo)
        logits = modelo(x)[:, 0]
        probabilidades.append(logits.sigmoid().cpu().numpy())
    puntuaciones = np.concatenate(probabilidades)
    assert np.isfinite(puntuaciones).all()

    filas = []
    for porcentaje in range(5, 100, 5):
        umbral = porcentaje / 100
        marca = puntuaciones >= umbral
        vp = int(np.count_nonzero(marca & mascaras_val))
        fp = int(np.count_nonzero(marca & ~mascaras_val))
        fn = int(np.count_nonzero(~marca & mascaras_val))
        filas.append(dict(epoca=epoca, umbral=umbral, vp=vp, fp=fp, fn=fn,
                          **metricas(vp, fp, fn)))
    return filas, puntuaciones[ejemplos]


def mostrar_validacion(fotos_val, mascaras_val, ejemplos, alturas_val,
                       antes, despues, original, mejor):
    fig, ejes = plt.subplots(3, 4, figsize=(10, 8), layout='constrained')
    for j, i in enumerate(ejemplos):
        foto, ref = fotos_val[i], mascaras_val[i]
        ejes[j, 0].imshow(foto)
        ejes[j, 0].set_ylabel(f'{alturas_val[i]} m')
        ejes[j, 1].imshow(ref, cmap='gray')
        for ax, prob, punto in [(ejes[j, 2], antes[j], original), (ejes[j, 3], despues[j], mejor)]:
            marca = prob >= punto['umbral']
            vista = (foto * .64).astype('uint8')
            vista[ref & marca] = [25, 240, 153]
            vista[~ref & marca] = [255, 132, 27]
            vista[ref & ~marca] = [80, 176, 255]
            ax.imshow(vista)
    for ax in ejes.flat:
        ax.set(xticks=[], yticks=[])
    for ax, titulo in zip(ejes[0], ['Foto', 'Anotación', 'Original', 'Ajustada']):
        ax.set_title(titulo)
    plt.show()


class BloqueConv(nn.Module):
    """Dos convoluciones 3 × 3 que conservan el alto y el ancho del mapa."""
    def __init__(self, entrada, salida):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(entrada, salida, 3, padding=1, bias=False),
            nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
            nn.Conv2d(salida, salida, 3, padding=1, bias=False),
            nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetPP(nn.Module):
    """Cada nodo combina detalle de su nivel y contexto del nivel inferior."""
    def __init__(self):
        super().__init__()
        for nivel in range(5):
            ancho = 32 * 2**nivel
            for paso in range(5 - nivel):
                entrada = (3 if nivel == 0 else ancho//2) if paso == 0 else (paso+2)*ancho
                self.add_module(f'conv{nivel}_{paso}', BloqueConv(entrada, ancho))
        self.final = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        nodos = {}
        for nivel in range(5):
            if nivel:
                x = F.max_pool2d(nodos[nivel-1, 0], 2)
            nodos[nivel, 0] = getattr(self, f'conv{nivel}_0')(x)
            for paso in range(1, nivel+1):
                i = nivel-paso
                detalle = [nodos[i, j] for j in range(paso)]
                contexto = F.interpolate(nodos[i+1, paso-1], scale_factor=2,
                                         mode='bilinear', align_corners=True)
                entrada = torch.cat([*detalle, contexto], dim=1)
                nodos[i, paso] = getattr(self, f'conv{i}_{paso}')(entrada)
        return self.final(nodos[0, 4])


def capas(a, b, k=1, paso=1, radio=1, activar=True, dropout=False):
    conv = nn.Conv2d(a, b, k, stride=paso, padding=(k//2)*radio, dilation=radio, bias=False)
    etapas = [conv, nn.BatchNorm2d(b)]
    if activar:
        etapas.append(nn.ReLU())
    if dropout:
        etapas.append(nn.Dropout(.1))
    return nn.Sequential(*etapas)


class Conv(nn.Module):
    def __init__(self, a, b, paso=1, radio=1):
        super().__init__()
        self.block = capas(a, b, 3, paso, radio)

    def forward(self, x):
        return self.block(x)


class Residuo(nn.Module):
    def __init__(self, a, b, paso):
        super().__init__()
        self.conv1 = Conv(a, b, paso)
        self.conv2 = capas(b, b, 3, activar=False)
        self.shortcut = capas(a, b, paso=paso, activar=False) if a != b else nn.Identity()

    def forward(self, x):
        return F.relu(self.conv2(self.conv1(x)) + self.shortcut(x))


def ampliar(x, referencia, esquinas=True):
    return F.interpolate(x, size=referencia.shape[-2:], mode='bilinear', align_corners=esquinas)


class Global(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = capas(512, 256)

    def forward(self, x):
        return ampliar(self.conv(F.adaptive_avg_pool2d(x, 1)), x)


class DeepLab(nn.Module):
    """Dilataciones de tres tamaños, detalle local y contexto global."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.stem = nn.Sequential(Conv(3, 32, 2), Conv(32, 32))
        for i,b in enumerate((64,128,256,512), 1):
            bloque = nn.Sequential(Residuo(b//2,b,2 if i<4 else 1), Residuo(b,b,1))
            self.encoder.add_module(f'layer{i}',bloque)
        self.aspp = nn.Module()
        self.aspp.branch1 = capas(512,256)
        for i,r in enumerate((6,12,18), 2):
            self.aspp.add_module(f'branch{i}',Conv(512,256,radio=r))
        self.aspp.branch5 = Global()
        self.aspp.project = capas(1280,256,dropout=True)
        self.low_level_project = capas(64,48)
        self.decoder = nn.Sequential(Conv(304,256), Conv(256,256), nn.Dropout(.1), nn.Conv2d(256,1,1))

    def forward(self, x):
        e = self.encoder
        detalle = e.layer1(e.stem(x))
        fondo = e.layer4(e.layer3(e.layer2(detalle)))
        ramas = [getattr(self.aspp,f'branch{i}')(fondo) for i in range(1,6)]
        contexto = ampliar(self.aspp.project(torch.cat(ramas,1)), detalle)
        mezcla = torch.cat([contexto,self.low_level_project(detalle)],1)
        return ampliar(self.decoder(mezcla), x)


def secuencia(mapa):
    return mapa.flatten(2).transpose(1,2)


def imagen(tokens, h, w):
    return tokens.transpose(1,2).reshape(len(tokens),-1,h,w)


class Atencion(nn.Module):
    """Cada consulta puede utilizar información de toda la ventana."""
    def __init__(self, canales, cabezas, reduccion):
        super().__init__()
        self.cabezas = cabezas
        self.q = nn.Linear(canales, canales)
        self.kv = nn.Linear(canales, 2*canales)
        self.proj = nn.Linear(canales, canales)
        if reduccion>1:
            self.sr = nn.Conv2d(canales, canales, reduccion, stride=reduccion)
            self.norm = nn.LayerNorm(canales)

    def forward(self, x, h, w):
        b,n,c = x.shape
        def dividir(a):
            return a.reshape(b,-1,self.cabezas,c//self.cabezas).transpose(1,2)
        contexto = self.norm(secuencia(self.sr(imagen(x,h,w)))) if hasattr(self,'sr') else x
        q = dividir(self.q(x))
        k,v = map(dividir, self.kv(contexto).chunk(2,dim=-1))
        pesos = ((q @ k.transpose(-2,-1)) * (c//self.cabezas)**(-.5)).softmax(-1)
        return self.proj((pesos @ v).transpose(1,2).reshape(b,n,c))


class BloqueAtencion(nn.Module):
    def __init__(self, c, cabezas, reduccion):
        super().__init__()
        self.norm1 = nn.LayerNorm(c)
        self.attn = Atencion(c,cabezas,reduccion)
        self.norm2 = nn.LayerNorm(c)
        self.ffn = nn.Module()
        self.ffn.fc1 = nn.Linear(c,4*c)
        self.ffn.dwconv = nn.Module()
        self.ffn.dwconv.dwconv = nn.Conv2d(4*c,4*c,3,padding=1,groups=4*c)
        self.ffn.fc2 = nn.Linear(4*c,c)

    def forward(self, x, h, w):
        x = x + self.attn(self.norm1(x),h,w)
        f = self.ffn
        detalle = f.dwconv.dwconv(imagen(f.fc1(self.norm2(x)),h,w))
        return x + f.fc2(F.gelu(secuencia(detalle)))


class SegFormer(nn.Module):
    def __init__(self):
        super().__init__()
        e = self.encoder = nn.Module()
        d = self.decode_head = nn.Module()
        a = 3
        for i,(c,r) in enumerate(zip((32,64,160,256),(8,4,2,1)),1):
            k,paso = (7,4) if i==1 else (3,2)
            parche = nn.Module()
            parche.proj = nn.Conv2d(a,c,k,stride=paso,padding=k//2)
            parche.norm = nn.LayerNorm(c)
            e.add_module(f'patch_embed{i}',parche)
            e.add_module(f'block{i}',nn.ModuleList([BloqueAtencion(c,c//32,r) for _ in range(2)]))
            e.add_module(f'norm{i}',nn.LayerNorm(c))
            d.add_module(f'linear_c{i}',nn.Conv2d(c,256,1))
            a = c
        d.fuse = capas(1024,256,dropout=True)
        d.classifier = nn.Conv2d(256,1,1)

    def forward(self, x):
        e,d = self.encoder,self.decode_head
        actual = x
        niveles = []
        for i in range(1,5):
            parche = getattr(e,f'patch_embed{i}')
            mapa = parche.proj(actual)
            h,w = mapa.shape[-2:]
            tokens = parche.norm(secuencia(mapa))
            for bloque in getattr(e,f'block{i}'):
                tokens = bloque(tokens,h,w)
            actual = imagen(getattr(e,f'norm{i}')(tokens),h,w)
            rasgos = getattr(d,f'linear_c{i}')(actual)
            niveles.append(ampliar(rasgos,niveles[0],False) if niveles else rasgos)
        return ampliar(d.classifier(d.fuse(torch.cat(niveles,1))),x,False)
