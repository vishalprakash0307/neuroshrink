import torch.nn as nn
from torchvision.models import resnet18
from models.dendritic_layers import DendriticConv2d

def convert_to_dendritic(module, sparsity=0.5):
    for name, layer in module.named_children():
        if isinstance(layer, nn.Conv2d):
            setattr(
                module,
                name,
                DendriticConv2d(
                    layer.in_channels,
                    layer.out_channels,
                    layer.kernel_size,
                    layer.stride,
                    layer.padding,
                    sparsity
                )
            )
        else:
            convert_to_dendritic(layer, sparsity)

def get_dendritic_model(num_classes=10):
    model = resnet18(weights=None)
    convert_to_dendritic(model, sparsity=0.5)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
