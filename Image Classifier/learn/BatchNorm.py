import torch
import torch.nn as nn

bn = nn.BatchNorm2d(num_features=3)
x = torch.randn(4, 3, 8, 8) * 100 + 50   # giá trị lệch, trung bình ~50, dao động lớn
print('x', x)

out = bn(x)
print(out)
print(x.mean().item(), x.std().item())     # ví dụ ~50, ~100 (lệch, không chuẩn)
print(out.mean().item(), out.std().item()) # gần 0, gần 1 (đã chuẩn hóa)