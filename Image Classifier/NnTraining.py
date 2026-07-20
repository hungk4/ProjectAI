from torch import optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)
        self.layer2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.layer1(x)
        x = F.relu(x)
        x = self.layer2(x)
        return x

model = SimpleNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(10):
    total_loss = 0
    for images, labels in train_loader:
        images = images.view(images.size(0), -1) # flatten : (64, 1, 28, 28) → (64, 784)
        output = model(images)
        loss = criterion(output, labels)
        total_loss += loss.item()

        optimizer.zero_grad()    #reset gradient về 0
        loss.backward()         # tính gradient
        optimizer.step()        # cập nhật trọng số
    
    print(f"Epoch {epoch + 1}: Total Loss = {total_loss / len(train_loader):.4f}")


test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

model.eval()

correct = 0
total = 0

with torch.no_grad():  # Tắt việc ghi nhớ phép tính để tính gradient.
    for images, labels in test_loader:
        images = images.view(images.size(0), -1)  # flatten
        output = model(images)  # forward
        _, predicted = torch.max(output, dim=1)  # lấy nhãn dự đoán

        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        
accuracy = correct / total * 100
print(f"Test Accuracy: {accuracy:.2f}%")