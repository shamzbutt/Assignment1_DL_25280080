"""
run_all.py – AI600 Assignment 1 | End-to-end Pipeline
======================================================
Runs every coding component of the assignment in order:

    Part A  : EDA & Preprocessing
    Part B(a): Two-layer MLP from scratch (Sigmoid & ReLU)
    Part B(b): Gradient magnitude comparison
    Part C(b): Gradient-based feature attribution (Aggarwal 2.8)
    Part D  : Test evaluation & generalisation analysis
    Q2      : Shared bias gradient verification & convergence study

Usage
-----
    python run_all.py

Figures are saved to ./outputs/
"""

import os
import sys
import time
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

# ── Imports ───────────────────────────────────────────────────────────────────
from part_a_eda        import run_eda
from part_b_mlp_scratch import run_part_b_all
from part_c_attribution import run_part_c
from part_d_evaluation  import run_part_d
from question2_shared_bias import run_question2

np.random.seed(42)


def banner(text):
    width = 66
    print("\n" + "█" * width)
    print(f"█  {text:<{width-4}s}█")
    print("█" * width)


def main():
    t0 = time.time()

    banner("AI600 Deep Learning – Assignment 1 | Spring 2026")
    print(f"  Output directory: {os.path.join(ROOT, 'outputs')}")
    print(f"  Data directory  : {os.path.join(ROOT, 'data')}\n")

    # ── Part A: EDA ──────────────────────────────────────────────────────────
    banner("Part A – EDA & Preprocessing")
    data = run_eda()
    X_tr, y_tr, X_val, y_val, X_test, y_test = data[:6]
    feature_names, scaler, dummy_cols         = data[6], data[7], data[8]

    # Combined dataset for attribution
    X_all = np.vstack([X_tr, X_val])
    y_all = np.concatenate([y_tr, y_val])

    # ── Parts B(a) & B(b): MLP from scratch ──────────────────────────────────
    banner("Parts B(a) & B(b) – Two-Layer MLP from Scratch")
    hist_sig, params_sig, hist_relu, params_relu = run_part_b_all(
        X_tr, y_tr, X_val, y_val)

    # ── Part C(b): Feature Attribution ───────────────────────────────────────
    banner("Part C(b) – Gradient-Based Feature Attribution")
    ranked_features, ranked_scores = run_part_c(
        X_all, y_all, params_sig, params_relu, feature_names)

    # ── Part D: Test Evaluation ───────────────────────────────────────────────
    banner("Part D – Test Evaluation & Generalisation Analysis")
    test_acc = run_part_d(
        X_tr, y_tr, X_val, y_val, X_test, y_test,
        params_relu, hist_relu, ranked_features)

    # ── Question 2: Shared Bias ───────────────────────────────────────────────
    banner("Question 2 – Shared Bias Gradient & Convergence Study")
    run_question2(X=X_all, y=y_all, C=4)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    banner("COMPLETE – Summary of Results")
    print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │              Assignment 1 – Final Results               │
  ├──────────────────────────┬──────────────┬──────────────┤
  │  Metric                  │   Sigmoid    │     ReLU     │
  ├──────────────────────────┼──────────────┼──────────────┤
  │  Final Train Accuracy    │  {hist_sig['tr_acc'][-1]:.4f}      │  {hist_relu['tr_acc'][-1]:.4f}      │
  │  Final Val Accuracy      │  {hist_sig['val_acc'][-1]:.4f}      │  {hist_relu['val_acc'][-1]:.4f}      │
  │  Test Accuracy (ReLU)    │      —       │  {test_acc:.4f}      │
  └──────────────────────────┴──────────────┴──────────────┘

  Top-3 Features by Gradient Attribution:
""")
    for i, (name, score) in enumerate(zip(ranked_features[:3], ranked_scores[:3]), 1):
        print(f"    {i}. {name:<40s}  score={score:.6f}")

    outputs = os.path.join(ROOT, "outputs")
    figs = [f for f in os.listdir(outputs) if f.endswith(".png")]
    print(f"\n  Figures generated: {len(figs)}")
    for f in sorted(figs):
        print(f"    → outputs/{f}")
    print(f"\n  Total runtime: {elapsed:.1f}s")
    print("=" * 66)


if __name__ == "__main__":
    main()