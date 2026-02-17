

## Repository Structure

```
ai600-assignment1/
├── data/                   # Place train.csv and test.csv here
│   ├── train.csv
│   └── test.csv
├── src/
│   ├── part_a_eda.py           # Part A  – EDA & Preprocessing
│   ├── part_b_mlp_scratch.py   # Part B(a/b) – Two-layer MLP from NumPy scratch
│   ├── part_c_attribution.py   # Part C(b) – Gradient-based Feature Attribution
│   ├── part_d_evaluation.py    # Part D  – Test Evaluation & Generalisation
│   ├── question2_shared_bias.py# Q2  – Shared Bias Gradient & Convergence
│   └── utils.py                # Shared helpers (activations, init, forward, backward)
├── outputs/                # Auto-generated figures
├── run_all.py              # Run the entire assignment end-to-end
└── README.md
```

---

## Setup

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

> **No PyTorch required.** All neural network parts (B, C, D) are implemented in pure NumPy,
> satisfying the "no auto-differentiation libraries" constraint.

---

## Running

### Full pipeline (all parts in order):
```bash
python run_all.py
```

### Individual parts:
```bash
python src/part_a_eda.py
python src/part_b_mlp_scratch.py
python src/part_c_attribution.py
python src/part_d_evaluation.py
python src/question2_shared_bias.py
```

Figures are saved to `outputs/`.

---

## Summary of Results

| Part | Description | Key Result |
|------|-------------|------------|
| A | EDA & Preprocessing | 12 features after OHE; ~2–3% missing values; Moderate class dominates (56%) |
| B(a) | MLP from scratch | Sigmoid: 83.4% train / 82.5% val; ReLU: 83.9% train / 82.8% val |
| B(b) | Gradient magnitudes | Sigmoid: Layer-1 grads ~35% smaller (vanishing); ReLU: ratio ≈ 1.0 (healthy) |
| C(b) | Feature attribution | Top feature: `amenity_score`; consistent with EDA findings |
| D | Test evaluation | Train 83.9% → **Test 34.2%** — severe distribution shift |
| Q2 | Shared bias gradient | Shared bias couples gradient paths, slows convergence vs independent biases |

---

## AI Usage Disclosure 
This code was partially assisted by Claude.

---
