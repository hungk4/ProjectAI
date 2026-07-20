# Tổng hợp cú pháp thư viện — Dự án Image Classifier

## 1. Tensor cơ bản (`torch`)

```python
torch.tensor([[1,2],[3,4]])      # tạo tensor từ list
torch.randn(3, 4, 5)             # tensor ngẫu nhiên (phân phối chuẩn), shape tùy ý
x.shape                          # xem kích thước
x.dtype                          # kiểu dữ liệu
x.view(batch, -1)                # reshape, -1 = tự tính chiều còn lại
x.size(0)                        # lấy giá trị 1 chiều cụ thể (vd batch size)
torch.max(output, dim=1)         # trả về (giá_trị_max, index_max) theo chiều dim
```

## 2. Dataset & DataLoader (`torchvision`, `torch.utils.data`)

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

datasets.MNIST(root='./data', train=True, download=True, transform=...)
datasets.CIFAR10(root='./data', train=True, download=True, transform=...)
# train=True/False: tập train/test | download: tự tải nếu chưa có

DataLoader(data, batch_size=64, shuffle=True, drop_last=False)
# shuffle: xáo trộn mỗi epoch | drop_last: bỏ batch cuối nếu thiếu

for images, labels in loader:   # lặp qua từng batch
    ...
```

## 3. Transform / Augmentation (`torchvision.transforms`)

```python
transforms.Compose([...])            # gộp nhiều transform, chạy tuần tự
transforms.ToTensor()                # PIL Image → Tensor, luôn đặt CUỐI
transforms.RandomCrop(32, padding=4) # thêm viền rồi cắt ngẫu nhiên
transforms.RandomHorizontalFlip()    # lật ngang ngẫu nhiên (p=0.5 mặc định)
```
Lưu ý: augment chỉ áp dụng cho **train**, test chỉ dùng `ToTensor()`.

## 4. Xây model (`torch.nn`)

```python
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        # khai báo layer ở đây
    def forward(self, x):
        # luồng tính toán ở đây
        return x
```

**Các layer đã dùng:**
```python
nn.Linear(in_features, out_features)
# output = x @ W.T + b, W shape (out, in)

nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
# kernel là trọng số HỌC ĐƯỢC (giống W). out_channels = số kernel = số feature map ra
# padding=1 + kernel=3 → giữ nguyên H,W

nn.MaxPool2d(kernel_size=2, stride=2)
# lấy max mỗi vùng, giảm H,W còn 1 nửa. Không có tham số học được → dùng lại được nhiều lần

nn.BatchNorm2d(num_features)
# num_features PHẢI khớp out_channels của Conv liền trước
# chuẩn hóa mean≈0, std≈1. Khác hành vi train/eval

nn.Dropout(p=0.5)
# tắt ngẫu nhiên p% giá trị lúc train. Đặt trước fc, KHÔNG đặt giữa các Conv
# Tự tắt khi eval
```

**Activation:**
```python
import torch.nn.functional as F
F.relu(x)   # max(0, x). Đặt giữa hidden layers, KHÔNG đặt ở layer output cuối
```

## 5. Loss (`torch.nn`)

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(output, labels)
# output: (batch, num_classes) điểm thô (chưa softmax)
# labels: (batch,) số nguyên, KHÔNG phải one-hot
# Tự làm Softmax bên trong. Loss ban đầu (random) ≈ -log(1/num_classes)
```

## 6. Optimizer (`torch.optim`)

```python
import torch.optim as optim

optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4, momentum=0.9)
# model.parameters(): toàn bộ W, b, kernel cần học
# lr: tốc độ học | weight_decay: phạt W lớn (chống overfit)
# momentum: giữ "đà" giữa các bước, giúp hội tụ mượt hơn
```

**3 bước cố định mỗi lần cập nhật (thứ tự bắt buộc):**
```python
optimizer.zero_grad()   # reset gradient về 0 (bắt buộc, quên → gradient cộng dồn sai)
loss.backward()         # tính gradient cho mọi tham số
optimizer.step()        # W_mới = W_cũ - lr × gradient
```

## 7. Train / Eval mode

```python
model.train()   # bật Dropout, BatchNorm dùng thống kê batch hiện tại
model.eval()    # tắt Dropout, BatchNorm dùng running stats đã tích lũy

with torch.no_grad():
    # tắt ghi nhớ gradient — dùng khi chỉ cần forward (test/inference)
    ...
```

## 8. Full pipeline mẫu (khung sườn)

```python
torch.manual_seed(42)   # cố định random để so sánh công bằng giữa các lần chạy

for epoch in range(N):
    model.train()
    for images, labels in train_loader:
        output = model(images)
        loss = criterion(output, labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            output = model(images)
            _, predicted = torch.max(output, dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    acc = correct / total * 100
```

---
