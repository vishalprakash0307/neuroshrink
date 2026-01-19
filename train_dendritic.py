import sys
import os

# ===== ADD PROJECT ROOT TO PYTHON PATH =====
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
# =========================================

import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from models.dendritic_resnet import get_dendritic_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    trainset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True
    )

    model = get_dendritic_model().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    start = time.time()

    model.train()
    for epoch in range(1):  # keep 1 epoch for demo
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    end = time.time()

    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/dendritic.pth")

    print("Training time:", end - start)


if __name__ == "__main__":
    main()
