"""CrackFormer-II para crack537.pth. Referencia: LouisNUST/CrackFormer-II, 1d701ae.

Implementación para inferencia y ajuste de la fusión. Se mantienen los nombres de
las claves y la reutilización del segundo bloque del codificador en niveles 3–5.
La salida es el mapa combinado, antes de la sigmoide.
"""
import torch
from torch import nn
from torch.nn import functional as F


def norma(c):
    return nn.GroupNorm(c//4, c)


def proyeccion(a, b):
    return nn.Sequential(nn.Conv2d(a,b,1,bias=False), norma(b))


def conv(a, b):
    return nn.Conv2d(a,b,3,padding=1)


class Atencion(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.queries = proyeccion(c,64)
        self.keys = proyeccion(c,16)
        self.values = proyeccion(c,c//4)
        self.embedding = nn.Parameter(torch.empty(16,1,1,7,7))

    def forward(self, x):
        b,c,h,w = x.shape
        q = self.queries(x).reshape(b,4,16,h*w)
        k = self.keys(x).flatten(2).softmax(-1)
        v = self.values(x)
        # La primera rama resume el contenido de toda la foto.
        resumen = k @ v.flatten(2).transpose(1,2)
        escena = torch.einsum('bhkn,bkv->bhvn', q, resumen)
        # La segunda busca continuidad en una vecindad de 7 × 7.
        vecinos = F.conv3d(v[:,None],self.embedding,padding=(0,3,3)).flatten(3)
        local = torch.einsum('bhkn,bkvn->bhvn', q, vecinos)
        return (escena+local).reshape(b,c,h,w)


class Mezcla(nn.Module):
    def __init__(self,c):
        super().__init__()
        r = c//4
        self.fc1 = nn.Conv2d(c,r,1)
        self.gn1 = norma(r)
        self.dwconv = nn.Module()
        self.dwconv.dwconv = nn.Conv2d(r,r,3,padding=1,groups=r//4)
        self.gn2 = norma(r)
        self.fc2 = nn.Conv2d(r,c,1)
        self.gn3 = norma(c)

    def forward(self,x):
        z = self.gn1(self.fc1(x))
        z = F.gelu(self.gn2(self.dwconv.dwconv(z)))
        return self.gn3(self.fc2(z))


class Transformer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.attn = Atencion(c)
        self.mlp = Mezcla(c)

    def forward(self,x):
        x = x+self.attn(x)
        return x+self.mlp(x)


class Paso(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        r = max(a,b)//4
        m = self.conv = nn.Module()
        m.conv1 = nn.Conv2d(a,r,1,bias=False)
        m.bn1 = norma(r)
        m.conv2 = nn.Sequential(Transformer(r),nn.GELU())
        m.bn2 = norma(r)  # Claves presentes en el checkpoint, sin uso en el recorrido.
        m.conv3 = nn.Conv2d(r,b,1,bias=False)
        m.bn3 = norma(b)
        m.shortcut = nn.Identity() if a==b else nn.Sequential(nn.Conv2d(a,b,1),norma(b))

    def forward(self,x):
        m = self.conv
        z = m.conv2(F.gelu(m.bn1(m.conv1(x))))
        return F.gelu(F.gelu(m.bn3(m.conv3(z)))+m.shortcut(x))


class CrackFormerII(nn.Module):
    def __init__(self):
        super().__init__()
        canales = (64,128,256,512,512)
        for i,c in enumerate(canales,1):
            anterior = canales[i-2] if i>1 else 64
            down,up,at,fusion = [nn.Module() for _ in range(4)]
            self.add_module(f'down{i}',down)
            self.add_module(f'up{i}',up)
            self.add_module(f'LABlock_{i}',at)
            self.add_module(f'fuse{i}',fusion)
            if i==1:
                down.nn1 = nn.Module()
                down.nn1.conv = conv(3,64)
            else:
                down.nn1 = Paso(anterior,c)
            down.nn2 = Paso(c,c)
            up.nn1 = Paso(c,c)
            if i>=3:
                down.nn3 = Paso(c,c)
                up.nn2 = Paso(c,c)
                up.nn3 = Paso(c,anterior)
            else:
                up.nn2 = Paso(c,anterior)
            at.W_1 = nn.Sequential(conv(c,64),norma(64))
            at.psi = nn.Sequential(conv(64,64),norma(64),nn.Sigmoid())
            fusion.nn = nn.Module()
            fusion.nn.conv = conv(c+anterior,64)
            fusion.conv = conv(64,1)
        self.final = nn.Conv2d(5,1,1)

    def forward(self,x):
        niveles = []
        for i in range(1,6):
            d = getattr(self,f'down{i}')
            a = F.relu(d.nn1.conv(x)) if i==1 else d.nn1(x)
            b = d.nn2(a)
            detalle = d.nn2(b) if i>=3 else b
            x,indices = F.max_pool2d(detalle,2,return_indices=True)
            niveles.append((a,b,detalle,indices))
        mapas = []
        for i in range(5,0,-1):
            a,b,detalle,indices = niveles.pop()
            u = getattr(self,f'up{i}')
            at = getattr(self,f'LABlock_{i}')
            fusion = getattr(self,f'fuse{i}')
            z = u.nn1(F.max_unpool2d(x,indices,2,output_size=detalle.size()))
            y = u.nn2(z)
            x = u.nn3(y) if i>=3 else y
            pistas = a+b+z+y if i>=3 else a+z
            puerta = at.psi(at.W_1(F.gelu(pistas)))
            rasgos = F.relu(fusion.nn.conv(torch.cat((detalle,x),1)))
            salida = fusion.conv(puerta*rasgos)
            mapas.append(F.interpolate(salida,scale_factor=2**(i-1),mode='bilinear',align_corners=False))
        return self.final(torch.cat(mapas,1))
