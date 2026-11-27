"""Run from the project root: python train.py"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, ConfusionMatrixDisplay

root = Path.cwd()
raw = pd.read_csv(root / "data/titanic.csv")
print("Missing values per column:")
print(raw.isna().sum())
data = raw.dropna().copy()
data["sex"] = data["sex"].map({"female": 1, "male": 0})
assert data.notna().all().all()
X = data[["pclass", "sex", "age", "fare"]]
y = data["survived"]
print(f"Retained {len(data)} of {len(raw)} passenger records.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
tree = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
pred = tree.predict(X_test)
base = baseline.score(X_test, y_test)
score = accuracy_score(y_test, pred)
mse = mean_squared_error(y_test, pred)
print(f"Train: {len(y_train)}, survival {y_train.mean():.1%}. Test: {len(y_test)}, survival {y_test.mean():.1%}.")
print(f"Baseline: {base:.1%}. Depth-4 test accuracy: {score:.1%}. MSE: {mse:.3f}.")

charts = root / "charts"
charts.mkdir(exist_ok=True)
matrix = confusion_matrix(y_test, pred, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ConfusionMatrixDisplay(matrix, display_labels=["Died", "Survived"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Survival predictions on held-out passengers")
fig.savefig(charts / "confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"Of those who died, {tn} were predicted to die and {fp} were predicted to survive.")
print(f"Of those who survived, {tp} were predicted to survive and {fn} were predicted to die.")

rows = []
for depth in range(1, 13):
    candidate = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
    rows.append((depth, candidate.score(X_train, y_train), candidate.score(X_test, y_test)))
sweep = pd.DataFrame(rows, columns=["depth", "training", "test"]).set_index("depth")
ax = sweep.plot(marker="o", color=["#206392", "#aa4727"], figsize=(8, 4.5))
ax.set(xlabel="Maximum tree depth", ylabel="Accuracy", title="Deeper trees fit more training passengers correctly", xticks=sweep.index)
ax.axvline(4, color="gray", linestyle=":", linewidth=1)
ax.figure.tight_layout()
ax.figure.savefig(charts / "tree_depth.png", dpi=150)
plt.close(ax.figure)
print(sweep.round(3))

importance = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importance.to_string(float_format=lambda x: f"{x:.1%}"))
