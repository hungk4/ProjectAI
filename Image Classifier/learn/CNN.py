import torch
import torch.nn as nn
import torch.nn.functional as F

conv = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, padding=1)
# in_channels=1 → số kênh màu ảnh đầu vào (MNIST đen trắng = 1)
# out_channels=4 → số lượng kernel (filter) sẽ dùng, mỗi kernel học phát hiện 1 loại đặc trưng khác nhau → cho ra 4 feature map
# kernel_size=3 → kích thước cửa sổ quét, ở đây là 3x3
# padding=1 → thêm viền số 0 xung quanh ảnh trước khi quét, để feature map ra không bị nhỏ hơn ảnh gốc (padding=1 với kernel 3x3 giữ nguyên kích thước H, W)

x = torch.rand(1, 1, 28, 28) # 1 ảnh, 1 kênh, 28x28
out = conv(x)
print(out.shape) # torch.Size([1, 4, 28, 28])
print(out)

pool = nn.MaxPool2d(kernel_size=2, stride=2)
# kernel_size=2 → vùng quét 2x2
# stride=2 → mỗi lần "nhảy" 2 pixel (không chồng lấn vùng quét) → kích thước ảnh giảm còn 1 nửa (28→14)
out2 = pool(out)
print(out2.shape)  # torch.Size([1, 4, 14, 14])
print(out2)



        


