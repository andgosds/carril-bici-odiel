"""Repetir la inferencia del cuaderno 13 con los pesos locales de 04–08.

Esta parte opcional solo recibe fotos, pesos y decisiones de validación.
Las anotaciones del Odiel se usan después, en el cuaderno.
"""
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from modelos_uav import BloqueConv, UNetPP, DeepLab, SegFormer
from crackformer import CrackFormerII


class UNet(nn.Module):
    """Misma estructura y nombres de parámetros que en el cuaderno 04."""

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        anterior = 3
        for nivel, canales in enumerate((32, 64, 128, 256), 1):
            self.add_module(f'enc{nivel}', BloqueConv(anterior, canales))
            self.add_module(f'up{nivel}', nn.ConvTranspose2d(canales * 2, canales, 2, stride=2))
            self.add_module(f'dec{nivel}', BloqueConv(canales * 2, canales))
            anterior = canales
        self.bottleneck = BloqueConv(256, 512)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        detalles = []
        for nivel in range(1, 5):
            detalle = getattr(self, f'enc{nivel}')(x)
            detalles.append(detalle)
            x = self.pool(detalle)
        x = self.bottleneck(x)
        for nivel in range(4, 0, -1):
            x = getattr(self, f'up{nivel}')(x)
            x = getattr(self, f'dec{nivel}')(torch.cat((x, detalles.pop()), dim=1))
        return self.out(x)


MODELOS = {
    'unet': (UNet, ('dec1', 'out')),
    'unetpp': (UNetPP, ('conv0_4', 'final')),
    'deeplabv3plus': (DeepLab, ('decoder',)),
    'segformer': (SegFormer, ('decode_head.fuse', 'decode_head.classifier')),
    'crackformer': (CrackFormerII, tuple(f'fuse{i}.conv' for i in range(1, 6)) + ('final',)),
}


def huella(ruta):
    with ruta.open('rb') as archivo:
        return hashlib.file_digest(archivo, 'sha256').hexdigest()


@torch.inference_mode()
def inferir(fotos, plan, originales=Path('multisource/models'), ajustes=Path('mis-resultados')):
    """Usar los CSV de validación y los pesos parciales de la misma ejecución."""
    dispositivo = 'cuda' if torch.cuda.is_available() and not os.getenv('ODIEL_CPU') else 'cpu'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    resultados = []
    duraciones = set()
    for clave, (clase, bloques) in MODELOS.items():
        par = {r['version']: r for r in plan if r['clave'] == clave}
        nombre = 'crack537.pth' if clave == 'crackformer' else clave + '_best_by_val_dice.pt'
        ruta = originales / nombre
        if huella(ruta) != par['original']['pesos_sha256']:
            raise ValueError(f'Comprueba los pesos originales de {clave}.')
        estado = torch.load(ruta, map_location='cpu', weights_only=True)
        red = clase()
        red.load_state_dict(estado if clave == 'crackformer' else estado['model_state_dict'])
        red.eval().to(dispositivo)
        with (ajustes / f'{clave}_epocas.csv').open(encoding='utf8', newline='') as archivo:
            filas = list(csv.DictReader(archivo))
        if len(filas) < 2 or [int(f['epoca']) for f in filas] != list(range(len(filas))):
            raise ValueError(f'Historial de épocas incompleto: {clave}')
        duraciones.add(len(filas) - 1)
        mejor = max(filas[1:], key=lambda f: float(f['dice']))
        umbral_base = float(filas[0]['umbral'])
        for version, punto in [('original', filas[0]), ('ajustada', mejor)]:
            if version == 'ajustada':
                ruta = ajustes / 'pesos' / f'{clave}_uav.pt'
                parcial = torch.load(ruta, map_location='cpu', weights_only=True)
                esperados = {k for k, _ in red.named_parameters() if k.startswith(tuple(b + '.' for b in bloques))}
                if set(parcial) != esperados:
                    raise ValueError(f'Faltan capas del ajuste o hay capas ajenas: {clave}')
                red.load_state_dict(parcial, strict=False)
            lotes = []
            for i in range(0, len(fotos), 2):
                x = torch.as_tensor(fotos[i:i+2], device=dispositivo).permute(0, 3, 1, 2)
                if clave == 'crackformer':
                    x = x.flip(1)  # BGR
                p = red(x.contiguous().float() / 255)[:, 0].sigmoid()
                lotes.append(p.cpu().numpy())
            prob = np.concatenate(lotes)
            umbral = float(punto['umbral'])
            if not np.isfinite(prob).all() or not 0 < umbral < 1:
                raise ValueError(f'Puntuaciones o umbral no válidos: {clave}')
            resultados.append(dict(clave=clave, modelo=par[version]['modelo'], version=version,
                                   epoca=int(punto['epoca']), umbral=umbral, umbral_base=umbral_base,
                                   pesos_sha256=huella(ruta), propio=prob >= umbral, fijo=prob >= umbral_base))
        del red
    if len(duraciones) != 1:
        raise ValueError('Para comparar tus cinco ajustes, utiliza el mismo número de épocas en 04–08.')
    return resultados
