import pandas as pd
import matplotlib.pyplot as plt
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import ConfusionMatrixDisplay

# Load Data (Glue code based on Workflow Page 3)
data = pd.read_csv("processed_data.csv")
TARGET_COLUMN = "RainToday"

# Source: "Model training with GitHub Actions" PDF, Page 6
X_train, X_test, y_train, y_test = train_test_split(
    data.drop(TARGET_COLUMN, axis=1), data[TARGET_COLUMN], random_state=1993
)

clf = RandomForestClassifier(
    max_depth=2, n_estimators=50, random_state=1993
)
clf.fit(X_train, y_train)

# Source: "Model training with GitHub Actions" PDF, Page 7
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# Save Metrics (Source: "Comparing metrics and plots in DVC" PDF, Page 2)
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}
with open("metrics.json", "w") as outfile:
    json.dump(metrics, outfile)

# Source: "Model training with GitHub Actions" PDF, Page 8
ConfusionMatrixDisplay.from_estimator(clf, X_test, y_test, cmap=plt.cm.Blues)
plt.savefig("confusion_matrix.png")

print("Training complete. Metrics and plots saved.")
