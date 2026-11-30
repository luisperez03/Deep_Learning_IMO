"""UNet-AT v3 (enmienda declarada el 2026-11-29, experiments/design_log.md, fila 6; etiqueta e3-protocolo-v3).

Red: la U-Net compacta a0593 de la busqueda de arquitectura del E2 (anchos 64, 256, 256; dropout 0,2 solo en el
nivel 3), la de mayor Dice medio en su fase 2. Se construye con training/compactas_e2.UNetBusqueda, la copia fiel de
la definicion del E2, y se crea primero: con la misma semilla global sus pesos iniciales son los de la U-Net a0593
del E2. Despues se crean dos cabezas 1x1 nuevas sobre el ultimo mapa del decodificador:
- la cabeza de mascara es la de UNetBusqueda (head): mascara completa con sigmoide, como las redes rivales;
- cabeza_prob (P) y cabeza_umbral (T), con B = sigmoid(k (P - T)), k = 50, entrenadas con las etiquetas C1
  (src/geometria_at.at_objetivos con g0 = 4) y la perdida de DBNet (original_model.perdida_db).

Perdida: L = Lmask + LAMBDA_AUX * Ldb.
- Lmask: la del E2 (0,5 BCE + 0,5 Dice suave por imagen en la zona valida; experimento_e2_colab.binary_loss).
- LAMBDA_AUX = 0,1, fijado antes de entrenar: al inicio Ldb vale cerca de 4,4 (history de UNet-AT, epoca 1) y Lmask
  cerca de 0,8, asi que el termino auxiliar pesa cerca de la mitad del principal.
- El brazo de control es la misma red con LAMBDA_AUX = 0 (P y T existen pero no reciben gradiente).

Inferencia (fijada antes de entrenar):
- mascara: sigmoid(head) >= 0,5;
- v3 (la salida del modelo): mascara UNIDA a los componentes de C2 chicos. C2 es el posproceso congelado de UNet-AT
  sobre P (geometria_at.at_post: umbral 0,3, area minima 9 px, puntaje 0,5, g0 = 4, expansion consistente en
  inglete). Se agregan solo los componentes de la salida de C2 con area < AREA_CHICA = 719 px, la mediana del area de
  region en train del E2 (corte del protocolo, §4). La idea: la mascara cubre las regiones medianas y grandes, donde
  C1 perdia (mejora_original/plan.md, 1.3), y C2 recupera rotulos chicos que la mascara no ve.
"""
import numpy as np
import torch
from scipy import ndimage
from torch import nn

from src import geometria_at as G
from src.original_model import K_BINARIZACION, perdida_db

ANCHOS, DROPOUT_NIVELES, DROPOUT_P = (64, 256, 256), (0, 0, 1), 0.2
LAMBDA_AUX = 0.1
AREA_CHICA = 719  # px a 256: mediana del area de region en train (eda del E2; cortes 174, 390, 719, 1398)


def _unet_busqueda():
    from training.compactas_e2 import UNetBusqueda
    return UNetBusqueda(ANCHOS, DROPOUT_NIVELES, DROPOUT_P)


class UNetV3(nn.Module):
    def __init__(self, k=K_BINARIZACION):
        super().__init__()
        self.red = _unet_busqueda()  # primero: mismos pesos iniciales que la U-Net a0593 con la misma semilla
        w1 = ANCHOS[0]
        self.cabeza_prob = nn.Conv2d(w1, 1, 1)
        self.cabeza_umbral = nn.Conv2d(w1, 1, 1)
        self.k = float(k)

    def _decodificador(self, x):
        r = self.red
        F = torch.nn.functional
        a = r.r1(r.e1(x))
        m = r.r2(r.e2(F.max_pool2d(a, 2)))
        c = r.r3(r.e3(F.max_pool2d(m, 2)))
        d = r.s2(r.d2(torch.cat([F.interpolate(c, size=m.shape[-2:], mode="nearest"), m], 1)))
        return r.s1(r.d1(torch.cat([F.interpolate(d, size=a.shape[-2:], mode="nearest"), a], 1)))

    def forward(self, x):
        d = self._decodificador(x)
        z = self.red.head(d)
        if not self.training:
            return z
        zp = self.cabeza_prob(d)
        p, t = torch.sigmoid(zp), torch.sigmoid(self.cabeza_umbral(d))
        return {"mascara": z, "prob": p, "thresh": t, "binary": torch.sigmoid(self.k * (p - t)), "logit_prob": zp}

    @torch.no_grad()
    def mascara_y_P(self, x):
        d = self._decodificador(x)
        return torch.sigmoid(self.red.head(d)), torch.sigmoid(self.cabeza_prob(d))


def perdida_v3(salida, objetivos, y, v, binary_loss, lambda_aux):
    """Lmask + lambda_aux * Ldb. y, v: (B, 1, H, W) float/bool. binary_loss: la del arnes del E2."""
    lm = binary_loss(salida["mascara"], y, v)
    if lambda_aux == 0:
        return lm
    return lm + lambda_aux * perdida_db(salida, objetivos)


def salida_v3(mascara_prob, P, v, area_chica=AREA_CHICA):
    """(mascara, v3) como bool (H, W) a partir de sigmoid(head) y P de una imagen. v: zona valida (bool)."""
    m = (mascara_prob >= 0.5) & v
    c2 = G.at_post(P, v, umbral=0.3, puntaje_min=0.5, g0=G.G0, consistente=True, inglete=True, area_min=9)
    etq, n = ndimage.label(c2, structure=np.ones((3, 3), bool))
    if n == 0:
        return m, m.copy()
    areas = ndimage.sum(np.ones_like(etq), etq, index=np.arange(1, n + 1))
    chicas = np.isin(etq, [i + 1 for i, a in enumerate(areas) if a < area_chica])
    return m, (m | chicas) & v
