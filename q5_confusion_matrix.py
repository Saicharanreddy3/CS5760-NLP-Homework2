"""
CS5760 - Natural Language Processing
Homework 2 - Q5: Evaluation Metrics from a Multi-Class Confusion Matrix
Student: Sai Charan Reddy Chitla
University of Central Missouri
Spring 2026
"""

import numpy as np

# ─────────────────────────────────────────────────────────────
# Confusion matrix input
# Rows = system prediction, Columns = gold (true) label
# Classes: [Cat, Dog, Rabbit]
# ─────────────────────────────────────────────────────────────
cm = np.array([
    [ 5, 10,  5],   # Predicted Cat
    [15, 20, 10],   # Predicted Dog
    [ 0, 15, 10],   # Predicted Rabbit
])

classes = ["Cat", "Dog", "Rabbit"]
n = len(classes)

# ─────────────────────────────────────────────────────────────
# Per-class Precision and Recall
# Precision = TP / (TP + FP)  →  TP / row total
# Recall    = TP / (TP + FN)  →  TP / column total
# ─────────────────────────────────────────────────────────────
per_class_p = []
per_class_r = []

print("=" * 50)
print("       Per-Class Metrics")
print("=" * 50)

for i in range(n):
    TP = cm[i, i]
    FP = cm[i, :].sum() - TP    # predicted class i, but gold is something else
    FN = cm[:, i].sum() - TP    # gold is class i, but predicted something else

    P = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    R = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    per_class_p.append(P)
    per_class_r.append(R)

    print(f"  {classes[i]:<8}  Precision = {P:.4f}   Recall = {R:.4f}")

# ─────────────────────────────────────────────────────────────
# Macro-Averaged Precision and Recall
# Simple average of per-class metrics (equal weight to all classes)
# ─────────────────────────────────────────────────────────────
macro_p = sum(per_class_p) / n
macro_r = sum(per_class_r) / n

print()
print("=" * 50)
print("       Macro Averaging")
print("=" * 50)
print(f"  Macro Precision = {macro_p:.4f}")
print(f"  Macro Recall    = {macro_r:.4f}")

# ─────────────────────────────────────────────────────────────
# Micro-Averaged Precision and Recall
# Pool all TP, FP, FN counts across classes, then compute metric
# Dominated by performance on the largest classes
# ─────────────────────────────────────────────────────────────
total_TP   = sum(cm[i, i] for i in range(n))
total_pred = cm.sum()   # sum of (TP + FP) across all classes
total_gold = cm.sum()   # sum of (TP + FN) across all classes

micro_p = total_TP / total_pred
micro_r = total_TP / total_gold

print()
print("=" * 50)
print("       Micro Averaging")
print("=" * 50)
print(f"  Micro Precision = {micro_p:.4f}")
print(f"  Micro Recall    = {micro_r:.4f}")

# ─────────────────────────────────────────────────────────────
# Interpretation
# ─────────────────────────────────────────────────────────────
print()
print("=" * 50)
print("       Interpretation")
print("=" * 50)
print("  Macro averaging gives equal weight to every class,")
print("  making it sensitive to rare-class performance.")
print("  Micro averaging is driven by the largest classes,")
print("  reflecting overall instance-level accuracy.")
