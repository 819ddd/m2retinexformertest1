# 在一个独立脚本里测试，不碰主代码库
# 用encoder第一级的真实维度做测试: [B, 40, H, W]（dim=40）
import torch
from pytorch_wavelets import DWTForward, DWTInverse

dwt = DWTForward(wave='haar', J=1)
idwt = DWTInverse(wave='haar')

x = torch.randn(2, 40, 64, 64)  # 模拟encoder第一级输入
LL, Yh = dwt(x)  # Yh是一个list，包含LH/HL/HH
x_recon = idwt((LL, Yh))
print(torch.allclose(x, x_recon, atol=1e-5))  # 验证能否还原