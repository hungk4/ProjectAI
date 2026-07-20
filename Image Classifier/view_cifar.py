import matplotlib.pyplot as plt
from torchvision import datasets, transforms

data = datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    image, label = data[i]
    ax.imshow(image.permute(1, 2, 0))  # (3,32,32) → (32,32,3) cho matplotlib
    ax.set_title(f"{classes[label]}", fontsize=14)
    ax.axis('off')

plt.suptitle("CIFAR-10 Sample Images", fontsize=18)
plt.tight_layout()
plt.savefig("cifar10_samples.png", dpi=150, bbox_inches='tight')
print("Saved: cifar10_samples.png")
plt.show()
