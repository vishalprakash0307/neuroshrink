import sys, os
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from models.baseline_resnet import get_baseline_model
from models.dendritic_resnet import get_dendritic_model

def count_params(model):
    return sum(p.numel() for p in model.parameters())

print("Baseline params:", count_params(get_baseline_model()))
print("Dendritic params:", count_params(get_dendritic_model()))
