NeuroShrink
Adaptive Dendritic Optimization for Efficient Neural Networks
NeuroShrink explores dendritic optimization in PyTorch to drastically reduce neural network size and computation. Inspired by biological neurons, this project achieves over 98% parameter and compute reduction while enabling adaptive, input-aware computation.

Problem Statement:
Modern neural networks rely on dense computation, leading to high inference cost, increased energy consumption, and limited deployment on edge and low-resource systems.
Many network connections contribute little to predictions but still incur full computational cost.

Core Idea:
NeuroShrink replaces standard dense convolutions with dendritic-style sparse convolutions inspired by biological dendrites.
These layers selectively activate computation using structured sparsity.
In addition, an adaptive dendritic mechanism dynamically adjusts dendritic branch utilization based on activation strength during inference, enabling input-aware computation instead of fixed sparsity.

Key Results:
Baseline ResNet-18: 11.18 million parameters
Dendritic ResNet-18: 175 thousand parameters
Reduction: 98.43% fewer parameters
Since convolutional computation scales with parameter count, this also implies a similar reduction in compute and energy usage.

Why This Matters
Dendritic optimization enables:
Lower inference and deployment cost
Reduced energy consumption
Efficient edge and mobile deployment
Although demonstrated on ResNet-18 for clarity and reproducibility, the approach is architecture-agnostic and applicable to larger vision models and transformer-based systems.

Project Structure:
neuroshrink/
├── models/
├── train/
├── evaluation/
├── results/
├── requirements.txt
└── README.md

How to Run:
Install dependencies:
pip install -r requirements.txt

Train baseline model:
python train/train_baseline.py

Train dendritic model:
python train/train_dendritic.py

Benchmark parameter reduction:
python evaluation/benchmark.py

Run adaptive dendritic demo:
python evaluation/adaptive_demo.py

Run compute analysis:
python evaluation/compute_analysis.py

Adaptive Dendritic Feature:
The adaptive dendritic extension dynamically scales dendritic branch activity based on input activation strength during inference, enabling input-aware computation rather than static sparsity.

Limitations:
Focused on efficiency rather than peak accuracy
Demonstrated on ResNet-18 for clarity
Adaptive behavior shown at inference time

Future Work:
Training-time adaptive dendrites
Integration with larger models and transformers
valuation on edge and low-power hardware

Built With:
Python
PyTorch
TorchVision
