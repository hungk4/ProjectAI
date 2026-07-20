import torch 
import torch.nn as nn
import torch.nn.functional as F

class CnnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding = 1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = nn.Linear(in_features=16*14*14, out_features=10)
    def forward(self, x):
        x = self.conv1(x)     # size: (1, 16, 28, 28)
        x = F.relu(x)         # size: (1, 16, 28, 28)
        x = self.pool(x)      # size: (1, 16, 14, 14)
        x = x.view(x.size(0), -1) # flatten -> size: (1, 16 * 14 * 14)
        x = self.fc(x)        # size: (1, 10)
        return x

x = torch.randn(1, 1, 28, 28)
model = CnnNet()
output = model(x)
print(output.shape)