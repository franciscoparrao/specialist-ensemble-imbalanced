# Specialist Ensembles for Cost-Sensitive Imbalanced Classification

Code for: *"Specialist Ensembles for Cost-Sensitive Imbalanced Classification: When Detecting Minority Cases Matters Most"*

## Key Contribution

We prove a **recall improvement bound** (Theorem 4):

$$\Delta\text{Recall} \geq \frac{\sqrt{H}}{\sigma} \cdot \phi(\bar{B}/\sigma)$$

where $H$ is bias heterogeneity. This provides a **principled criterion** ($H > H^*$) for predicting when specialization helps.

## Results Summary

| Metric | Value |
|--------|-------|
| Datasets | 22 (including KEEL with IR up to 41:1) |
| Baselines | 12 methods (SMOTEBoost, EasyEnsemble, etc.) |
| Our rank | 3rd (Static) and 5th (DSS) out of 12 |
| Theory validation | 9/14 improved, 0 degraded, +2.0% mean recall |

**When to use**: Cost-sensitive scenarios where $C_{FN}/C_{FP} \geq 5$

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from ablation_experiments import SpecialistEnsemble

# Theory-guided weighting (recommended)
model = SpecialistEnsemble(weighting='theory_guided', n_specialists=3)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Access learned biases
print(model.biases_)   # {'minority': 0.12, 'balanced': 0.03, 'majority': -0.08}
print(model.weights_)  # Theory-guided weights
```

## Reproducing Paper Results

### Ablation Study (Table 6: Fixed vs Theory-Guided)

```bash
python ablation_experiments.py
```

Output:
```
Improved: 9/14 (64%)
Degraded: 0/14 (0%)
Mean Recall: 0.859 → 0.879 (+2.0%)
```

### Generate Figures

```bash
python generate_figures.py
```

Generates:
- `fig_cd_diagram.pdf` - Critical Difference diagram (Nemenyi test)
- `fig_theory_validation.pdf` - H vs ΔRecall (validates Theorem 4)
- `fig_cost_sensitivity.pdf` - Win rate vs cost ratio

## Repository Structure

```
├── ablation_experiments.py       # SpecialistEnsemble + ablation study
├── ase_implementation.py         # Adaptive Specialist Ensemble (ASE)
├── generate_figures.py           # Paper figures
├── specialist_ensemble_paper.tex # LaTeX source
├── requirements.txt              # Dependencies
└── fig_*.pdf                     # Generated figures
```

## Method Comparison

| Method | Best For | Our Advantage |
|--------|----------|---------------|
| SMOTEBoost | Balanced F1 | +16.4% recall on yeast5 |
| EasyEnsemble | Max recall | Better precision control |
| RF+Threshold | Simple baseline | Theoretical foundation |

## Citation

```bibtex
@article{parra2025specialist,
  title={Specialist Ensembles for Cost-Sensitive Imbalanced Classification:
         When Detecting Minority Cases Matters Most},
  author={Parra, Francisco},
  journal={Journal of Machine Learning Research},
  year={2025}
}
```

## License

MIT License
