"""
================================================================================
  DecodeLabs | Batch 2026 | Artificial Intelligence
  Project 2: Data Classification Using AI
  Algorithm : K-Nearest Neighbors (KNN)
  Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
================================================================================
  Pipeline  : Load → Scale → Split → Train → Predict → Evaluate
================================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — LOAD & EXPLORE THE DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  DECODELABS  |  PROJECT 2  |  DATA CLASSIFICATION USING AI")
print("=" * 60)

iris = load_iris()
X = iris.data          # Feature matrix  (150 × 4)
y = iris.target        # Label vector    (150,)
class_names = iris.target_names   # ['setosa', 'versicolor', 'virginica']
feature_names = iris.feature_names

df = pd.DataFrame(X, columns=feature_names)
df["species"] = [class_names[i] for i in y]

print("\n[1] DATASET OVERVIEW")
print(f"    Samples    : {X.shape[0]}")
print(f"    Features   : {X.shape[1]}  →  {feature_names}")
print(f"    Classes    : {len(class_names)}  →  {list(class_names)}")
print(f"    Class dist : {dict(zip(*np.unique(y, return_counts=True)))}")

print("\n[2] FIRST 5 ROWS")
print(df.head().to_string(index=False))

print("\n[3] STATISTICAL SUMMARY")
print(df.describe().round(2).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — FEATURE SCALING  (The Gatekeeper Rule)
# StandardScaler: mean = 0, variance = 1
# Prevents high-range features from dominating distance calculations in KNN.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] FEATURE SCALING  (StandardScaler)")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"    Raw   — mean: {X.mean(axis=0).round(2)}, std: {X.std(axis=0).round(2)}")
print(f"    Scaled— mean: {X_scaled.mean(axis=0).round(2)}, std: {X_scaled.std(axis=0).round(2)}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — TRAIN / TEST SPLIT  (Structural Integrity)
# 80% training (pattern recognition) | 20% testing (validation)
# shuffle=True removes order bias; random_state ensures reproducibility.
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, shuffle=True, random_state=42
)

print(f"\n[5] TRAIN / TEST SPLIT  (80 / 20)")
print(f"    Training samples : {X_train.shape[0]}")
print(f"    Testing  samples : {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — CHOOSE OPTIMAL K  (Elbow Method)
# Loop K from 1 to 20, record error rate, pick the elbow point.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] FINDING OPTIMAL K  (Elbow Method — K = 1 to 20)")
error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

optimal_k = int(np.argmin(error_rates)) + 1
print(f"    Optimal K selected : {optimal_k}  (lowest error rate: {min(error_rates):.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — TRAIN THE MODEL  (Scikit-learn Workflow)
# Instantiate → Fit → Predict
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[7] MODEL TRAINING  (KNeighborsClassifier, K = {optimal_k})")
model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)          # FIT  — memorise the map
predictions = model.predict(X_test)  # PREDICT — apply the logic
print("    Model trained and predictions generated.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — OUTPUT VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
acc = accuracy_score(y_test, predictions)
f1  = f1_score(y_test, predictions, average="weighted")

print("\n[8] PERFORMANCE METRICS")
print(f"    Accuracy  : {acc * 100:.2f}%")
print(f"    F1 Score  : {f1:.4f}  (weighted)")
print("\n    Classification Report:")
print(classification_report(y_test, predictions, target_names=class_names))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — VISUALISATIONS
# Four plots saved as a single figure:
#   1. Elbow Curve        — optimal K selection
#   2. Confusion Matrix   — diagnostic tool (TP / FP / FN / TN)
#   3. Feature Pair Plot  — raw data distribution
#   4. Prediction Results — actual vs predicted on test set
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = ["#1B3A6B", "#E8622A", "#4CAF7D"]   # DecodeLabs: navy, orange, green
sns.set_style("whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "DecodeLabs | Project 2: Data Classification Using AI\nIris Dataset — KNN Classifier",
    fontsize=14, fontweight="bold", color="#1B3A6B", y=1.01
)

# ── Plot 1: Elbow Curve ──────────────────────────────────────────────────────
ax1 = axes[0, 0]
ax1.plot(k_range, error_rates, marker="o", color="#1B3A6B", linewidth=2, markersize=6)
ax1.axvline(optimal_k, color="#E8622A", linestyle="--", linewidth=1.5, label=f"Optimal K = {optimal_k}")
ax1.scatter([optimal_k], [error_rates[optimal_k - 1]], color="#E8622A", s=120, zorder=5)
ax1.set_title("Elbow Curve — Choosing Optimal K", fontweight="bold")
ax1.set_xlabel("K Value")
ax1.set_ylabel("Error Rate")
ax1.legend()
ax1.set_xticks(list(k_range))

# ── Plot 2: Confusion Matrix ─────────────────────────────────────────────────
ax2 = axes[0, 1]
cm = confusion_matrix(y_test, predictions)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
    ax=ax2, linewidths=0.5, cbar=False
)
ax2.set_title("Confusion Matrix", fontweight="bold")
ax2.set_xlabel("Predicted Label")
ax2.set_ylabel("True Label")

# ── Plot 3: Feature Scatter (Petal Length vs Petal Width) ────────────────────
ax3 = axes[1, 0]
for idx, cls in enumerate(class_names):
    mask = y == idx
    ax3.scatter(
        X[mask, 2], X[mask, 3],
        label=cls, color=PALETTE[idx], alpha=0.75, edgecolors="white", s=60
    )
ax3.set_title("Feature Distribution\n(Petal Length vs Petal Width)", fontweight="bold")
ax3.set_xlabel("Petal Length (cm)")
ax3.set_ylabel("Petal Width (cm)")
ax3.legend(title="Species")

# ── Plot 4: Actual vs Predicted on Test Set ──────────────────────────────────
ax4 = axes[1, 1]
x_axis = np.arange(len(y_test))
ax4.scatter(x_axis, y_test,       color="#1B3A6B", label="Actual",    marker="o", s=50, alpha=0.8)
ax4.scatter(x_axis, predictions,  color="#E8622A", label="Predicted", marker="x", s=60, linewidths=1.5)
ax4.set_title("Actual vs Predicted — Test Set", fontweight="bold")
ax4.set_xlabel("Sample Index")
ax4.set_ylabel("Class (0=Setosa, 1=Versicolor, 2=Virginica)")
ax4.set_yticks([0, 1, 2])
ax4.set_yticklabels(class_names)
ax4.legend()

plt.tight_layout()
output_path = "/mnt/user-data/outputs/decodelabs_p2_results.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n[9] Visualisation saved → {output_path}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — LIVE PREDICTION DEMO
# ─────────────────────────────────────────────────────────────────────────────
print("\n[10] LIVE PREDICTION DEMO")
demo_samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # should be setosa
    [6.0, 2.9, 4.5, 1.5],   # should be versicolor
    [6.7, 3.1, 5.6, 2.4],   # should be virginica
])
demo_scaled = scaler.transform(demo_samples)
demo_preds  = model.predict(demo_scaled)

headers = ["Sepal L", "Sepal W", "Petal L", "Petal W", "Prediction"]
print(f"    {'  '.join(f'{h:>10}' for h in headers)}")
print("    " + "-" * 62)
for sample, pred in zip(demo_samples, demo_preds):
    vals = "  ".join(f"{v:>10.1f}" for v in sample)
    print(f"    {vals}  {class_names[pred]:>10}")

print("\n" + "=" * 60)
print("  PROJECT 2 COMPLETE — DecodeLabs Batch 2026")
print("=" * 60)
