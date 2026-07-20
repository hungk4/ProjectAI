import torch 
import torch.nn as nn
import torch.optim as optim
from NN import SimpleNet

model = SimpleNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

x = torch.randn(4, 784)          # 4 ảnh giả
y = torch.tensor([1, 3, 5, 7])   # nhãn giả


for i in range(20):
    output = model(x)
    loss = criterion(output, y)
    print(f"Loss {i}:", loss.item())

    optimizer.zero_grad()    #reset gradient về 0
    loss.backward()         # tính gradient
    optimizer.step()        # cập nhật trọng số

if __name__ == "__main__":
    pass