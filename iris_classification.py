"""CodeAlpha Task 1: classify Iris flowers from the supplied Kaggle CSV."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
images = root / "images"
images.mkdir(exist_ok=True)
df = pd.read_csv(root / "Iris.csv")
print(df.head())
print(df.describe())
print("Missing values per column:")
print(df.isna().sum())
print(df["Species"].value_counts())

# Id identifies the row. Only the four measurements should influence distance.
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
X = df[features]
y = df["Species"].str.removeprefix("Iris-")
if X.isna().any().any() or y.isna().any():
    raise ValueError("Please check the CSV for missing measurements or labels.")

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for species, color, marker in zip(sorted(y.unique()), ["#068579", "#db7124", "#5154ad"], ["o", "^", "s"]):
    group = df[y == species]
    ax.scatter(group.PetalLengthCm, group.PetalWidthCm, label=species,
               color=color, marker=marker, alpha=0.75, edgecolors="white", s=60)
ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)", title="Iris species by petal measurements")
ax.legend()
fig.savefig(images / "iris_scatter.png", dpi=200)
plt.close(fig)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Fit the scaler on the training set only.
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
print(f"Test accuracy: {accuracy_score(y_test, pred):.2%}")
print(classification_report(y_test, pred))
results = df.loc[X_test.index, ["Id"]].copy()
results["Actual"] = y_test
results["Predicted"] = pred
results.sort_values("Id").to_csv(root / "test_predictions.csv", index=False)
print("Misclassified flowers:")
print(results[results.Actual != results.Predicted])

chart = ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", colorbar=False)
chart.ax_.set_title("Iris classification | 30 test samples")
chart.figure_.tight_layout()
chart.figure_.savefig(images / "confusion_matrix.png", dpi=200)
plt.close(chart.figure_)

new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=features)
print("Predicted flower:", model.predict(new_flower)[0])
