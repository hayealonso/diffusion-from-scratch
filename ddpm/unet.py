"""U-Net pequeña con embedding de tiempo, siguiendo la arquitectura de DDPM (Apéndice B).

Igual que el paper: bloques residuales con GroupNorm, embedding sinusoidal de t sumado en cada
bloque, self-attention en la resolución 16x16 y dropout. Lo que cambia es el tamaño: el modelo de
CIFAR-10 del paper usa ch=128 y ch_mult=(1, 2, 2, 2) (35,7M parámetros); aquí se reduce ch.

El embedding sinusoidal se toma de diffusers (componente auxiliar); el resto es propio.
Con `num_classes` se suma un embedding de clase, con una etiqueta nula extra para la guía.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import get_timestep_embedding


def _norm(ch):
    return nn.GroupNorm(num_groups=min(32, ch), num_channels=ch)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch, dropout):
        super().__init__()
        self.norm1=_norm(in_ch)
        self.conv1=nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj=nn.Linear(emb_ch, out_ch)
        self.norm2=_norm(out_ch)
        self.dropout=nn.Dropout(dropout)
        self.conv2=nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # el bloque arranca como identidad
        nn.init.zeros_(self.conv2.bias)
        self.skip=nn.Conv2d(in_ch, out_ch, 1) if in_ch!=out_ch else nn.Identity()

    def forward(self, x, emb):
        h=self.conv1(F.silu(self.norm1(x)))
        h=h+self.emb_proj(F.silu(emb))[:, :, None, None]
        h=self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.skip(x)+h


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm=_norm(ch)
        self.qkv=nn.Conv2d(ch, 3*ch, 1)
        self.proj=nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w=x.shape
        q, k, v=self.qkv(self.norm(x)).reshape(b, 3, c, h*w).unbind(1)
        out=F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x+self.proj(out.transpose(1, 2).reshape(b, c, h, w))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv=nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv=nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, ch=64, ch_mult=(1, 2, 2, 2), num_res_blocks=2,
                 attn_resolutions=(16,), dropout=0.1, img_size=32, num_classes=None):
        super().__init__()
        self.ch=ch
        self.num_classes=num_classes
        emb_ch=4*ch

        self.time_mlp=nn.Sequential(nn.Linear(ch, emb_ch), nn.SiLU(), nn.Linear(emb_ch, emb_ch))
        if num_classes is not None:
            # índice num_classes = etiqueta "nula" para la guía sin clasificador
            self.null_label=num_classes
            self.class_emb=nn.Embedding(num_classes+1, emb_ch)

        self.conv_in=nn.Conv2d(in_ch, ch, 3, padding=1)

        # camino de bajada
        self.down=nn.ModuleList()
        skip_chs=[ch]
        cur_ch, res=ch, img_size
        for level, mult in enumerate(ch_mult):
            out_ch=ch*mult
            for _ in range(num_res_blocks):
                self.down.append(ResBlock(cur_ch, out_ch, emb_ch, dropout))
                cur_ch=out_ch
                if res in attn_resolutions:
                    self.down.append(AttnBlock(cur_ch))
                skip_chs.append(cur_ch)
            if level!=len(ch_mult)-1:
                self.down.append(Downsample(cur_ch))
                res//=2
                skip_chs.append(cur_ch)

        # centro
        self.mid=nn.ModuleList([
            ResBlock(cur_ch, cur_ch, emb_ch, dropout),
            AttnBlock(cur_ch),
            ResBlock(cur_ch, cur_ch, emb_ch, dropout),
        ])

        # camino de subida: num_res_blocks + 1 bloques por nivel, cada uno consume un skip
        self.up=nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            out_ch=ch*mult
            for _ in range(num_res_blocks+1):
                self.up.append(ResBlock(cur_ch+skip_chs.pop(), out_ch, emb_ch, dropout))
                cur_ch=out_ch
                if res in attn_resolutions:
                    self.up.append(AttnBlock(cur_ch))
            if level!=0:
                self.up.append(Upsample(cur_ch))
                res*=2
        assert not skip_chs

        self.norm_out=_norm(cur_ch)
        self.conv_out=nn.Conv2d(cur_ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t, y=None):
        emb=get_timestep_embedding(t, self.ch, flip_sin_to_cos=True, downscale_freq_shift=0)
        emb=self.time_mlp(emb.to(x.dtype))
        if self.num_classes is not None:
            if y is None:
                y=torch.full((x.shape[0],), self.null_label, device=x.device, dtype=torch.long)
            emb=emb+self.class_emb(y)

        h=self.conv_in(x)
        hs=[h]
        for layer in self.down:
            if isinstance(layer, ResBlock):
                h=layer(h, emb)
                hs.append(h)
            elif isinstance(layer, AttnBlock):
                h=layer(h)
                hs[-1]=h  # el skip se toma después de la atención
            else:
                h=layer(h)
                hs.append(h)

        for layer in self.mid:
            h=layer(h, emb) if isinstance(layer, ResBlock) else layer(h)

        for layer in self.up:
            if isinstance(layer, ResBlock):
                h=layer(torch.cat([h, hs.pop()], dim=1), emb)
            else:
                h=layer(h)

        return self.conv_out(F.silu(self.norm_out(h)))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
