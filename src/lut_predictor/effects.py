import numpy as np
def adaptive_strength(current,reference,base=1.):
    if not 0<=base<=1: raise ValueError("base must be in [0,1]")
    a=np.asarray(current,dtype=np.float32); b=np.asarray(reference,dtype=np.float32)
    if a.shape[-1]!=3 or b.shape[-1]!=3 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError("expected finite RGB")
    axes_a=tuple(range(a.ndim-1)); axes_b=tuple(range(b.ndim-1))
    return float(base*np.exp(-2*np.mean(np.abs(a.mean(axes_a)-b.mean(axes_b)))))
def film_tone(image,contrast=1.05,saturation=1.05,shadow_lift=.015,highlight_compression=.08,grain=0.,seed=None):
    x=np.asarray(image,dtype=np.float32)
    if x.shape[-1]!=3 or not np.isfinite(x).all() or min(contrast,saturation,grain)<0: raise ValueError("invalid image or parameter")
    y=(x-.5)*contrast+.5; lum=y@np.array([.2126,.7152,.0722],dtype=np.float32)
    y=lum[...,None]+(y-lum[...,None])*saturation+shadow_lift*(1-np.clip(lum,0,1))[...,None]-highlight_compression*np.clip(lum,0,1)[...,None]**3
    if grain: y+=np.random.default_rng(seed).normal(0,grain,y.shape)
    return np.clip(y,0,1)
def classify_aspect(width,height,tolerance=.015):
    if width<=0 or height<=0: raise ValueError("positive dimensions required")
    r=width/height
    for v,n in ((2.,"2.00:1 Superscope-compatible framing"),(1.85,"1.85:1 Flat"),(2.39,"2.39:1 widescreen")):
        if abs(r-v)<=tolerance: return n
    return f"{r:.3f}:1 unclassified"
def desqueeze_dimensions(width,height,squeeze):
    if min(width,height)<=0 or squeeze<=0: raise ValueError("positive dimensions and squeeze required")
    return round(width*squeeze),height
def flatten_cels(image,levels=8):
    x=np.asarray(image,dtype=np.float32)
    if levels<2 or x.shape[-1]!=3: raise ValueError("invalid levels or image")
    return np.round(np.clip(x,0,1)*(levels-1))/(levels-1)
def extract_line_art(image,threshold=.12):
    x=np.asarray(image,dtype=np.float32); y=x@np.array([.2126,.7152,.0722])
    gx=np.zeros_like(y); gy=np.zeros_like(y); gx[:,1:-1]=(y[:,2:]-y[:,:-2])*.5; gy[1:-1,:]=(y[2:,:]-y[:-2,:])*.5
    return np.hypot(gx,gy)>=threshold
