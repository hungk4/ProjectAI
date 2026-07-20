import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(784, 128)
        self.layer2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x

if __name__ == "__main__":
    model = SimpleNet()
    x = torch.randn(1, 784)
    output = model(x)
    print("Output shape:", output.shape)
    
    print("Shape của W trong layer 1:", model.layer1.weight.shape)
    print("Shape của b trong layer 1:", model.layer1.bias.shape)
    
    print("Shape của W trong layer 2:", model.layer2.weight.shape)
    print("Shape của b trong layer 2:", model.layer2.bias.shape)
