import sys, os
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from models.baseline_resnet import get_baseline_model
from models.dendritic_resnet import get_dendritic_model

def params(model):
    return sum(p.numel() for p in model.parameters())

baseline = params(get_baseline_model())
dendritic = params(get_dendritic_model())

print("Baseline params:", baseline)
print("Dendritic params:", dendritic)
print("Estimated compute reduction:", round(100 * (1 - dendritic / baseline), 2), "%")
