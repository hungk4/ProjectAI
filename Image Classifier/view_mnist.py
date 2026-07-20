import matplotlib.pyplot as plt
from torchvision import datasets, transforms

data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    image, label = data[i]
    ax.imshow(image.squeeze(), cmap='gray')  # squeeze() bỏ chiều kênh (1,28,28) → (28,28)
    ax.set_title(f"Label: {label}", fontsize=14)
    ax.axis('off')

plt.suptitle("MNIST Sample Images", fontsize=18)
plt.tight_layout()
plt.savefig("mnist_samples.png", dpi=150, bbox_inches='tight')
print("Saved: mnist_samples.png")
plt.show()
