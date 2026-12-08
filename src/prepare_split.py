import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

data_dir = Path(__file__).resolve().parents[1] / "data"
profiles = defaultdict(list)
labels = {}

with (data_dir / "biodeg.csv").open(newline="") as file:
    for row_number, row in enumerate(csv.reader(file, delimiter=";"), start=1):
        profile = tuple(float(value) for value in row[:-1])
        label = row[-1].strip()
        if profile in labels and labels[profile] != label:
            raise ValueError(f"Conflicting class at row {row_number}")
        labels[profile] = label
        profiles[profile].append(row_number)

rng = random.Random(42)
test_profiles = set()

for label in ("RB", "NRB"):
    candidates = [profile for profile in profiles if labels[profile] == label]
    test_count = round(len(candidates) * 0.20)
    test_profiles.update(rng.sample(candidates, test_count))

assignments = []
counts = Counter()
for profile, row_numbers in profiles.items():
    subset = "test" if profile in test_profiles else "train"
    for row_number in row_numbers:
        assignments.append((row_number, subset))
        counts[subset, labels[profile]] += 1

output = data_dir / "biodeg_split.csv"
with output.open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["row", "split"])
    writer.writerows(sorted(assignments))

for subset in ("train", "test"):
    rb = counts[subset, "RB"]
    nrb = counts[subset, "NRB"]
    print(f"{subset}: {rb + nrb} rows | RB: {rb} | NRB: {nrb}")
print(f"Saved: {output.name}")
