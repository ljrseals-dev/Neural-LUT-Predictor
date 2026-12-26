"""Optional independently designed neural research model; no pretrained weights."""
def build_model(lut_size=17,channels=32):
    try:
        import torch
        from torch import nn
    except ImportError as e: raise RuntimeError("install lut-predictor[neural]") from e
    if lut_size not in (17,33,65): raise ValueError("invalid LUT size")
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,channels,5,2,2),nn.ReLU(),nn.Conv2d(channels,channels*2,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        def forward(self,x): return self.net(x)
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.reference_encoder=Encoder(); self.target_encoder=Encoder(); self.head=nn.Sequential(nn.Linear(channels*4,channels*4),nn.ReLU(),nn.Linear(channels*4,lut_size**3*3),nn.Sigmoid())
        def forward(self,reference,target): return self.head(torch.cat((self.reference_encoder(reference),self.target_encoder(target)),1)).reshape(-1,lut_size,lut_size,lut_size,3)
    return Net()
def apply_lut_torch(image,table):
    import torch
    if image.ndim!=4 or image.shape[1]!=3 or table.ndim!=5: raise ValueError("expected BCHW image and BNNNN3 table")
    b,_,h,w=image.shape; n=table.shape[1]; p=image.permute(0,2,3,1).clamp(0,1)*(n-1); lo=p.floor().long(); hi=(lo+1).clamp(max=n-1); d=p-lo
    out=torch.zeros_like(p); batch=torch.arange(b,device=image.device)[:,None,None]
    for ri in (0,1):
     for gi in (0,1):
      for bi in (0,1):
       ix=hi[...,0] if ri else lo[...,0]; iy=hi[...,1] if gi else lo[...,1]; iz=hi[...,2] if bi else lo[...,2]
       weight=(d[...,0] if ri else 1-d[...,0])*(d[...,1] if gi else 1-d[...,1])*(d[...,2] if bi else 1-d[...,2])
       out+=table[batch,ix,iy,iz]*weight[...,None]
    return out.permute(0,3,1,2)
