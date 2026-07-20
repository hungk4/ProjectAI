from torchvision import datasets, transforms

data = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())

image, label = data[0]
print(image.shape)
print(label)