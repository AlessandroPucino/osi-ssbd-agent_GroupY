# OSI Scientific SSbD Agent for Ready Biodegradability

This command-line agent answers two questions about a substance. What classification does the dataset record? What class does our model predict from its molecular descriptors?

Search by chemical name, CAS Registry Number or dataset row. RB means *readily biodegradable*. NRB means *not readily biodegradable*.

## Data

The [UCI QSAR biodegradation dataset](https://archive.ics.uci.edu/dataset/254/qsar+biodegradation) contains 1,055 records with 41 molecular descriptors and one recorded class per row. There are 356 RB and 699 NRB records.

- `data/biodeg.csv` contains the original semicolon-separated descriptors and labels.
- `data/biodeg_named.csv` links the original one-based row numbers to chemical names and identifiers where available. The lookup table includes CAS number, SMILES, match status and name source. Identifier matching used the [supplementary dataset](https://mdpi-res.com/d_attachment/ijerph/ijerph-17-09322/article_deploy/ijerph-17-09322-s001.zip).
- `src/prepare_split.py` generates `data/biodeg_split.csv`. It keeps identical descriptor profiles together. The data checks found three repeated profiles, all with consistent labels.

## Setup and model training

Run the following commands from the repository root. The team VM uses Python 3.14. If the project virtual environment already exists, start with the dependency installation command.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/prepare_split.py
.venv/bin/python src/train_model.py
.venv/bin/python src/evaluate_model.py
```

On the team VM, if creating a new environment reports that `ensurepip` is unavailable, use the following setup before installing the requirements:

```bash
python3 -m venv --without-pip .venv
curl -fL https://bootstrap.pypa.io/get-pip.py -o .venv/get-pip.py
.venv/bin/python .venv/get-pip.py
```

Training saves the fitted standardization and logistic regression pipeline to `models/biodeg_logistic.joblib`.

## Run the agent on the team VM

In the first terminal, check whether the local Ollama server is running and start it if needed:

```bash
curl -fsS http://127.0.0.1:11434/api/version || ~/tools/ollama/bin/ollama serve
```

The application uses the local model `qwen2.5:0.5b`. From a second terminal, use either command:

```bash
.venv/bin/python src/lookup.py
.venv/bin/python src/lookup.py --predict
```

Enter `formic acid`, `64-18-6` or `4` at the prompt. Lookup retrieves the recorded classification. Prediction sends only the 41 descriptors to the classifier. Python compares the prediction with the recorded class. Ollama runs Qwen locally for the English reporting step.

## Evaluation

The split used 844 records for training and 211 for testing. Five-fold stratified group cross-validation on the training set gave a mean balanced accuracy of 84.6%. The final classifier was fitted on all 844 training records.

| Recorded class | Predicted RB | Predicted NRB |
| --- | ---: | ---: |
| RB | 54 | 17 |
| NRB | 14 | 126 |

On the held-out test set, 180 of 211 predictions were correct. Accuracy was 85.3% and balanced accuracy was 83.0%.

## Demo examples and scope

- **Formic acid, row 4, test set.** The predicted and recorded classes are both RB.
- **Methanesulfonic acid, row 7, training set.** The model predicts NRB and the dataset records RB. This example demonstrates how the application reports a disagreement.

Prediction by name requires an entry with precomputed descriptors. Applying the classifier to a new structure requires the same 41 descriptors in the same order.
