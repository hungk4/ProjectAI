# Tensor → Dataset/DataLoader → Model (Linear/CNN) → Loss → Backprop → Optimizer → Training Loop (epoch) → Evaluate (accuracy) → Augmentation → Overfitting handling


from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

torch.manual_seed(42)

transforms_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
])

train_data = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms_train)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

test_data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# shape 1 anh ([3, 32, 32]) (3 RGB, kich thuoc 32x32)
# Input:                    (batch, 3, 32, 32)
# conv1(3→32, pad=1):       (batch, 32, 32, 32)   # giữ nguyên kích thước nhờ padding
# pool(2,2):                (batch, 32, 16, 16)   # giảm nửa
# conv2(32→64, pad=1):      (batch, 64, 16, 16)   # giữ nguyên kích thước
# pool(2,2):                (batch, 64, 8, 8)     # giảm nửa lần nữa
# flatten:                  (batch, 64*8*8) = (batch, 4096)
# dropout
# fc(4096→10):              (batch, 10)
# conv1 → bn1 → ReLU → pool → conv2 → bn2 → ReLU → pool → flatten → dropout → fc
class CNNNetCifar(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(in_features=64*8*8, out_features=10)
    def forward(self, x):
        x = self.conv1(x) 
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

model = CNNNetCifar()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=1e-4)

best_test_accuracy = 0
patience = 3
counter = 0

for epoch in range(30):
    # ---- Training ----
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        output = model(images)
        loss = criterion(output, labels)
        total_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # print(f"Epoch {epoch + 1}: Total Loss = {total_loss / len(train_loader):.4f}")
    
    # ---- Evaluate ngay sau mỗi epoch ----
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    test_accuracy = correct / total * 100

    print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Test Acc={test_accuracy:.2f}%")
    
    # ---- Early Stopping ----
    if test_accuracy > best_test_accuracy:
        best_test_accuracy = test_accuracy
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping triggered.")
            break

# test_data = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
# test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# model.eval()

# correct = 0
# total = 0

# with torch.no_grad():
#     for images, labels in test_loader:
#         output = model(images)
#         _, predicted = torch.max(output, dim=1)
#         correct += (predicted == labels).sum().item()
#         total += labels.size(0)

# accuracy = correct / total * 100
# print(f"Test Accuracy: {accuracy:.2f}%")