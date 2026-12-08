import csv
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

project = Path(__file__).resolve().parents[1]
data = project / "data"

with (data / "biodeg_split.csv").open(newline="") as file:
    split = {
        int(record["row"]): record["split"]
        for record in csv.DictReader(file)
    }

features = []
labels = []
groups = []
profile_ids = {}

with (data / "biodeg.csv").open(newline="") as file:
    for row_number, row in enumerate(csv.reader(file, delimiter=";"), start=1):
        if split[row_number] != "train":
            continue

        descriptors = tuple(float(value) for value in row[:-1])
        group_id = profile_ids.setdefault(descriptors, len(profile_ids))
        features.append(descriptors)
        labels.append(row[-1].strip())
        groups.append(group_id)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000),
)

validation = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(
    model, features, labels,
    groups=groups,
    cv=validation,
    scoring="balanced_accuracy",
)

model.fit(features, labels)

output = project / "models" / "biodeg_logistic.joblib"
output.parent.mkdir(exist_ok=True)
joblib.dump(model, output)

print(f"Training rows: {len(features)}")
print(f"Descriptors per molecule: {len(features[0])}")
print(f"Mean validation balanced accuracy (5 folds): {scores.mean():.1%}")
print(f"Model saved to: {output.relative_to(project)}")
