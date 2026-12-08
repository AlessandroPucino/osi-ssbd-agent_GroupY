import argparse
import csv
import subprocess
from pathlib import Path

dataset = Path(__file__).resolve().parents[1] / "data" / "biodeg_named.csv"
ollama = Path.home() / "tools" / "ollama" / "bin" / "ollama"

def report_in_english(first, second):
    prompt = (
        "Choose the clearer of these two English reports for a student. "
        "Reply with the digit 1 or 2 only.\n"
        f"1. {first}\n2. {second}"
    )
    try:
        result = subprocess.run(
            [str(ollama), "run", "qwen2.5:0.5b", prompt],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return first
    return second if result.stdout.strip() == "2" else first


with dataset.open(encoding="utf-8-sig", newline="") as file:
    records = {int(record["row"]): record for record in csv.DictReader(file)}

parser = argparse.ArgumentParser()
parser.add_argument("--predict", action="store_true", help="Predict the class using the trained model")
args = parser.parse_args()

query = input("Enter a row number, chemical name, or CAS number: ").strip()

if not query:
    raise SystemExit("Please enter a row number, chemical name, or CAS number.")

if query.isascii() and query.isdigit():
    row_number = int(query)
    if row_number not in records:
        raise SystemExit(f"Row not found. Choose a row from 1 to {max(records)}.")
else:
    search_name = query.casefold()
    matches = [
        number
        for number, entry in records.items()
        if search_name == entry["chemical_name"].strip().casefold()
        or query == entry["cas_rn"].strip()
    ]

    if not matches:
        raise SystemExit("No matching substance found in the dataset.")

    if len(matches) > 1:
        numbers = ", ".join(str(number) for number in matches)
        raise SystemExit(f"Multiple records found. Search by row number: {numbers}")

    row_number = matches[0]

record = records[row_number]
name = record["chemical_name"].strip() or "Name unavailable"
label = record["class"].strip()
definitions = {
    "RB": "readily biodegradable",
    "NRB": "not readily biodegradable",
}
if label not in definitions:
    raise SystemExit(f"Unknown class in dataset: {label}")

if args.predict:
    import joblib

    model_path = dataset.parents[1] / "models" / "biodeg_logistic.joblib"
    model = joblib.load(model_path)

    with (dataset.parent / "biodeg.csv").open(newline="") as file:
        reader = csv.reader(file, delimiter=";")
        raw_row = next(row for number, row in enumerate(reader, start=1) if number == row_number)

    descriptors = [float(value) for value in raw_row[:-1]]
    predicted = model.predict([descriptors])[0]

    with (dataset.parent / "biodeg_split.csv").open(newline="") as file:
        subset = next(
            entry["split"] for entry in csv.DictReader(file)
            if int(entry["row"]) == row_number
        )

    print(f"Substance: {name} | Row: {row_number} | Dataset split: {subset}")
    print(f"Model prediction: {predicted} ({definitions[predicted]})")
    print(f"Recorded class:   {label} ({definitions[label]})")

    agreement = "agrees with" if predicted == label else "differs from"
    predicted_text = f"{definitions[predicted]} ({predicted})"
    recorded_text = f"{definitions[label]} ({label})"

    first = (
        f"The model predicts that {name} is {predicted_text}. "
        f"This {agreement} the recorded classification of {recorded_text}."
    )
    second = (
        f"For {name}, the model predicts {predicted_text}. "
        f"This prediction {agreement} the dataset, which lists the substance "
        f"as {recorded_text}."
    )
    print(report_in_english(first, second))
    raise SystemExit(0)

cas = record["cas_rn"].strip()
identity = f"{name} (CAS {cas})" if cas else name
classification = f"{definitions[label]} ({label})"
first = (
    f"The dataset lists {identity} in row {row_number} "
    f"and classifies it as {classification}."
)
second = (
    f"Row {row_number} identifies the substance as {identity}. "
    f"Its recorded classification is {classification}."
)
if not cas:
    first += " No CAS number is recorded for this entry."
    second += " No CAS number is recorded for this entry."

print(report_in_english(first, second))
