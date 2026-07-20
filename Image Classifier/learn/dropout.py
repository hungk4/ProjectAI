import torch
import torch.nn as nn

dropout = nn.Dropout(p=0.5)
x = torch.ones(10)   # 10 giá trị đều là 1

dropout.train()   # chế độ train — Dropout hoạt động
print(dropout(x))   # ví dụ: tensor([2,0,2,0,0,2,2,0,2,0]) -- 1 số bị tắt về 0

dropout.eval()    # chế độ eval — Dropout tắt (không hoạt động)
print(dropout(x))   # tensor([1,1,1,1,1,1,1,1,1,1]) -- giữ nguyên