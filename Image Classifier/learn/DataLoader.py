from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)


image, label = train_data[0]
print(image.shape)  # torch.Size([1, 28, 28])
print(label)

if __name__ == "__main__":
    for images, labels in train_loader:
        print('Images shape: ',images.shape)   # torch.Size([64, 1, 28, 28])  (batch_size, channel, height, width) = (64 ảnh, 1 kênh, 28 cao, 28 rộng)
        print('Images: ',images)
        print('-----------------')
        print('Labels shape: ',labels.shape)   # torch.Size([64])
        print('Labels: ',labels)
        break   # chỉ xem 1 batch rồi dừng