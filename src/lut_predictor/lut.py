"""Validated 3D LUT, trilinear application and .cube I/O."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
SIZES=(17,33,65)
@dataclass(frozen=True)
class LUT3D:
    table: np.ndarray
    domain_min: tuple=(0.,0.,0.)
    domain_max: tuple=(1.,1.,1.)
    def __post_init__(self):
        a=np.asarray(self.table,dtype=np.float32)
        if a.ndim!=4 or a.shape[:3]!=(a.shape[0],)*3 or a.shape[3]!=3 or a.shape[0] not in SIZES: raise ValueError("table must be NxNxNx3 with N in 17,33,65")
        if not np.isfinite(a).all(): raise ValueError("non-finite LUT")
        lo,hi=np.asarray(self.domain_min),np.asarray(self.domain_max)
        if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(hi<=lo): raise ValueError("invalid domain")
        object.__setattr__(self,"table",a.copy())
    @property
    def size(self): return self.table.shape[0]
    def to_cube(self,path):
        with open(path,"w",encoding="utf8") as f:
            f.write(f'TITLE "lut-predictor"\nLUT_3D_SIZE {self.size}\n')
            f.write("DOMAIN_MIN "+" ".join(map(str,self.domain_min))+"\nDOMAIN_MAX "+" ".join(map(str,self.domain_max))+"\n")
            for b in range(self.size):
                for g in range(self.size):
                    for r in range(self.size): f.write("{:.9g} {:.9g} {:.9g}\n".format(*self.table[r,g,b]))
    @classmethod
    def from_cube(cls,path):
        n=None; lo=(0.,0.,0.); hi=(1.,1.,1.); rows=[]
        for raw in Path(path).read_text(encoding="utf8").splitlines():
            s=raw.split("#",1)[0].strip()
            if not s or s.startswith("TITLE"): continue
            p=s.split()
            if p[0]=="LUT_3D_SIZE" and len(p)==2: n=int(p[1])
            elif p[0] in ("DOMAIN_MIN","DOMAIN_MAX") and len(p)==4:
                v=tuple(map(float,p[1:])); lo=v if p[0]=="DOMAIN_MIN" else lo; hi=v if p[0]=="DOMAIN_MAX" else hi
            elif p[0].startswith("LUT_1D"): raise ValueError("1D/mixed LUT unsupported")
            else:
                if len(p)!=3: raise ValueError("malformed .cube row")
                rows.append(list(map(float,p)))
        if n not in SIZES or len(rows)!=n**3: raise ValueError("invalid LUT size or entry count")
        # .cube order is red-fastest; internal axes are R,G,B.
        a=np.asarray(rows,dtype=np.float32).reshape(n,n,n,3).transpose(2,1,0,3)
        return cls(a,lo,hi)
def identity_lut(size=33):
    if size not in SIZES: raise ValueError("size must be 17, 33 or 65")
    a=np.linspace(0,1,size,dtype=np.float32); r,g,b=np.meshgrid(a,a,a,indexing="ij")
    return LUT3D(np.stack((r,g,b),-1))
def apply_lut(image,lut):
    x=np.asarray(image,dtype=np.float32)
    if x.shape[-1]!=3 or not np.isfinite(x).all(): raise ValueError("expected finite RGB")
    p=np.clip((x-np.asarray(lut.domain_min))/(np.asarray(lut.domain_max)-np.asarray(lut.domain_min)),0,1)*(lut.size-1)
    lo=np.floor(p).astype(int); hi=np.minimum(lo+1,lut.size-1); d=p-lo; out=np.zeros_like(p)
    for ri in (0,1):
      for gi in (0,1):
       for bi in (0,1):
        ix=hi[...,0] if ri else lo[...,0]; iy=hi[...,1] if gi else lo[...,1]; iz=hi[...,2] if bi else lo[...,2]
        w=(d[...,0] if ri else 1-d[...,0])*(d[...,1] if gi else 1-d[...,1])*(d[...,2] if bi else 1-d[...,2])
        out+=lut.table[ix,iy,iz]*w[...,None]
    return out
