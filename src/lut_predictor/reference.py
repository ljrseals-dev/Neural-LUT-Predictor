from dataclasses import dataclass
import numpy as np
from .lut import LUT3D
@dataclass(frozen=True)
class ReferenceStats:
    mean: tuple
    shadow: tuple
    highlight: tuple
    contrast: float
    saturation: float
def analyze_reference(image):
    a=np.asarray(image,dtype=np.float32)
    if a.ndim!=3 or a.shape[-1]!=3 or not a.size or not np.isfinite(a).all(): raise ValueError("expected finite RGB image")
    a=np.clip(a,0,1).reshape(-1,3); y=a@np.array([.2126,.7152,.0722])
    return ReferenceStats(tuple(a.mean(0)),tuple(a[y<=np.quantile(y,.2)].mean(0)),tuple(a[y>=np.quantile(y,.8)].mean(0)),float(y.std()),float((a.max(1)-a.min(1)).mean()))
def build_lut(stats,size=33,strength=1.):
    if size not in (17,33,65) or not 0<=strength<=1: raise ValueError("invalid size or strength")
    q=np.linspace(0,1,size,dtype=np.float32); r,g,b=np.meshgrid(q,q,q,indexing="ij"); x=np.stack((r,g,b),-1)
    y=x@np.array([.2126,.7152,.0722],dtype=np.float32); m=np.asarray(stats.mean); sh=np.asarray(stats.shadow); hi=np.asarray(stats.highlight)
    mapped=x+strength*((1-y)[...,None]**2*(sh-m)*.18+y[...,None]**2*(hi-m)*.12+(m-m.mean())*.12)
    return LUT3D(np.clip(mapped,0,1))
