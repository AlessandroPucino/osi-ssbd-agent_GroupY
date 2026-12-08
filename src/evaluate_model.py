import csv
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

project = Path(__file__).resolve().parents[1]
data = project / "data"

with (data / "biodeg_split.csv").open(newline="") as file:
    test_rows = {
        int(record["row"])
        for record in csv.DictReader(file)
        if record["split"] == "test"
    }

features = []
recorded = []
with (data / "biodeg.csv").open(newline="") as file:
    for row_number, row in enumerate(csv.reader(file, delimiter=";"), start=1):
        if row_number in test_rows:
            features.append([float(value) for value in row[:-1]])
            recorded.append(row[-1].strip())

if not test_rows or len(features) != len(test_rows):
    raise SystemExit("Test rows are missing. Check the dataset and split file.")

model = joblib.load(project / "models" / "biodeg_logistic.joblib")
predicted = model.predict(features)

matrix = confusion_matrix(recorded, predicted, labels=["RB", "NRB"])
correct = int(matrix.trace())

print(f"Test molecules: {len(recorded)}")
print(f"Correct predictions: {correct}/{len(recorded)}")
print(f"Test accuracy: {accuracy_score(recorded, predicted):.1%}")
print(f"Test balanced accuracy: {balanced_accuracy_score(recorded, predicted):.1%}")
print()
print("Recorded class | Predicted RB | Predicted NRB")
for label, counts in zip(["RB", "NRB"], matrix):
    print(f"{label:14} | {counts[0]:12} | {counts[1]:13}")
