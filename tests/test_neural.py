import pytest
torch=pytest.importorskip("torch")
from lut_predictor.neural import build_model,apply_lut_torch
def test_shape_and_gradients():
 m=build_model(17,8); a=torch.rand(1,3,32,32); table=m(a,a)
 assert table.shape==(1,17,17,17,3)
 x=torch.rand(1,3,8,8,requires_grad=True); apply_lut_torch(x,table).mean().backward()
 assert x.grad is not None and torch.isfinite(x.grad).all()
