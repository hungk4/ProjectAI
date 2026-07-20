import torch 
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader



# output = torch.tensor([2.0, 0.5, 0.1]) # model đoán cho 1 ảnh, 3 class
# label = torch.tensor([2]) 

criterion = nn.CrossEntropyLoss()
# loss = criterion(output, label)
# print(loss)

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)
        self.layer2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x

model = SimpleNet()


train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)


if __name__ == "__main__":
    for images, labels in train_loader:
        images = images.view(images.size(0), -1) # flatten : (64, 1, 28, 28) → (64, 784)
        output = model(images) 
        loss =  criterion(output, labels)
        print(loss)
        break