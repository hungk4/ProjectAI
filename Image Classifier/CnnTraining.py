from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch 
import torch.nn as nn
import torch.nn.functional as F

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

# shape 1 anh ([1, 28, 28]) (1 kenh den trang, kich thuoc 28x28)

class CnnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = nn.Linear(in_features=16*14*14, out_features=10)
    def forward(self, x):
        x = self.conv1(x) # size: (1, 16, 28, 28)
        x = F.relu(x)   # size: (1, 16, 28, 28)
        x = self.pool(x)    # size: (1, 16, 14, 14)
        x = x.view(x.size(0), -1)     # size: (1, 16*14*14)
        x = self.fc(x)  # size: (1, 10)
        return x

model = CnnNet()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(10):
    total_loss = 0
    for images, labels in train_loader:
        output = model(images) 
        loss = criterion(output, labels)
        total_loss += loss.item()
        optimizer.zero_grad() # reset gradient về 0
        loss.backward()     # tính gradient
        optimizer.step()    # cập nhật trọng số
    print(f"Epoch {epoch + 1}: Total Loss = {total_loss / len(train_loader):.4f}")

test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        _, predicted = torch.max(output, dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total * 100
print(f"Test Accuracy: {accuracy:.2f}%")

