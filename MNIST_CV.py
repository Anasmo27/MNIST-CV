# =========================
# Handwritten Digit Recognition (Digits Dataset) + Cross Validation
# =========================
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# 1) Load dataset
# -------------------------
digits = datasets.load_digits()
X = digits.images.reshape(len(digits.images), -1)  # flatten images (8x8 -> 64 features)
y = digits.target

# -------------------------
# 2) Models
# -------------------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# -------------------------
# 3) Cross Validation Setup
# -------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": make_scorer(accuracy_score),
    "precision": make_scorer(precision_score, average="macro"),
    "recall": make_scorer(recall_score, average="macro"),
    "f1": make_scorer(f1_score, average="macro"),
}

# -------------------------
# 4) Cross Validation Evaluation
# -------------------------
print("\n=== Cross-Validation Results (5-Fold) ===")
for name, model in models.items():
    results = {}
    for metric, scorer in scoring.items():
        scores = cross_val_score(model, X, y, cv=kf, scoring=scorer)
        results[metric] = (scores.mean(), scores.std())
    
    print(f"\n{name}:")
    for metric, (mean, std) in results.items():
        print(f"  {metric.capitalize():10s}: {mean:.4f} (+/- {std:.4f})")

# -------------------------
# 5) Train final model for visualization
# -------------------------
final_model = RandomForestClassifier(n_estimators=100, random_state=42)
final_model.fit(X, y)

# -------------------------
# 6) Visualization of predictions (random samples with true labels)
# -------------------------
fig, axes = plt.subplots(1, 6, figsize=(12, 4))

random_indices = np.random.choice(len(X), size=6, replace=False)

for ax, idx in zip(axes, random_indices):
    ax.imshow(X[idx].reshape(8, 8), cmap="gray")
    pred = final_model.predict([X[idx]])[0]
    true = y[idx]
    color = "green" if pred == true else "red"
    ax.set_title(f"T:{true}, P:{pred}", color=color)
    ax.axis("off")

plt.show()
