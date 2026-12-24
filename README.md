# Spam Detection API

![CI](https://github.com/ZahraMeshkati1/Spam-Detection/actions/workflows/ci.yml/badge.svg)

A spam classifier for short text messages, served as a small web API.
TF-IDF features feed a neural network (TensorFlow/Keras), and FastAPI exposes
the trained model over HTTP. The project started as a BSc experiment (one script
comparing four neural network designs) and was rebuilt as a tested, installable
Python application.

## What it does

- `POST /predict`: send a message, get the probability that it is spam
- `GET /health`: check that the service is running
- `python -m spamdetect.train`: compare four network designs, or train and save a model

## Quick start

Requires Python 3.10+. Windows PowerShell commands are shown; on macOS/Linux
activate the environment with `source .venv/bin/activate`.

```powershell
git clone https://github.com/ZahraMeshkati1/Spam-Detection.git
cd Spam-Detection
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Run the API

```powershell
uvicorn spamdetect.api:app
```

Interactive documentation: http://127.0.0.1:8000/docs

Example request (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"text": "WINNER!! You have won a prize, call now to claim"}'
```

Example request (macOS/Linux):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! You have won a prize, call now to claim"}'
```

Response (the probability varies with the trained model):

```json
{ "spam_probability": 0.9999, "is_spam": true }
```

Invalid input (empty text, missing field, more than 5,000 characters) returns
`422`. If no trained model is found, the API returns `503`.

### Run with Docker

Requires Docker Desktop (or Docker Engine with the Compose plugin). The image
contains the code, the dependencies and the saved model, so nothing else needs
to be installed.

```
docker compose up --build -d
docker compose ps
```

The API is then at http://127.0.0.1:8000 with the same endpoints as above
(`/docs`, `/health`, `/predict`). `docker compose ps` shows `healthy` once the
service is ready; Docker checks `/health` every 30 seconds. Stop everything with
`docker compose down`.

### Automate reports with n8n

`docker compose up -d` also starts [n8n](https://n8n.io) (pinned to version
3.7.5) at http://127.0.0.1:5678. The workflow in `n8n/spam-report.json` takes a
list of messages, scores each one through `/predict` and returns a report.

First-time setup:

1. Open http://127.0.0.1:5678 and create the owner account.
2. Create a workflow, open its `...` menu, choose "Import from file" and select
   `n8n/spam-report.json`.
3. Publish the workflow.

Then call the webhook:

```
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5678/webhook/spam-report -ContentType "application/json" -Body '{"messages": ["WINNER!! You have won a prize, call now to claim", "see you at lunch?"]}' | ConvertTo-Json -Depth 5
```

The report contains:

- `total`, `failed`: messages received, and messages that could not be scored
- `spam_count`, `ham_count`, `spam_rate`: counts and share of scored messages
  marked as spam
- `flagged`: messages marked as spam, most confident first
- `borderline`: scored messages with a spam probability between 0.2 and 0.8,
  whether or not they were marked as spam
- `errors`: messages the API rejected (for example empty text), with the reason

Inside the Compose network n8n calls the API at `http://api:8000/predict`.

### Train a model

```powershell
# compare the four network designs on one 80/20 split
python -m spamdetect.train compare --data data\sms\SMSSpamCollection

# train on all data and save the model the API loads
python -m spamdetect.train fit --data data\sms\SMSSpamCollection --arch relu_2 --out models\spam
```

### Tests and linting

```powershell
pytest
ruff check .
```

The tests train a tiny model on made-up messages, so they run in seconds and do
not depend on the dataset or on the saved model.

## How it works

1. **TF-IDF** turns each message into a vector of up to 5,000 word weights
   (word order is not kept). It is fitted on the training texts only.
2. A **neural network** (Keras) maps that vector to a spam probability. Four
   designs are compared: 2 or 3 hidden layers, with ReLU or tanh activation.
3. `SpamClassifier` bundles the vectorizer and the network, so they are always
   saved and loaded together. The API loads the saved model once and reuses it.

## Project structure

```
src/spamdetect/    data.py (loading), model.py (classifier), train.py (CLI), api.py (FastAPI)
tests/             pytest suite for data loading, the model and the API
data/sms/          SMS Spam Collection (see Data and credits)
models/spam/       saved model used by the API
experiments/       the original BSc script and its 100-email dataset (unchanged)
Dockerfile         image with the API and the saved model
docker-compose.yml runs the API and n8n with one command
n8n/               n8n workflow that scores messages and builds a report.
```

## Results (first look)

One stratified 80/20 split of the SMS Spam Collection: 4,459 training and
1,115 test messages. 13.4% of the messages are spam, so a model that always
answers "not spam" would reach 86.6% accuracy; F1 (spam class) is the more
informative column.

| Design                | Accuracy | F1    |
| --------------------- | -------- | ----- |
| 2 hidden layers, ReLU | 0.986    | 0.945 |
| 3 hidden layers, ReLU | 0.982    | 0.930 |
| 2 hidden layers, tanh | 0.986    | 0.945 |
| 3 hidden layers, tanh | 0.982    | 0.931 |

Numbers can differ slightly across machines and TensorFlow versions.

The validation is being extended with cross-validation (mean and standard
deviation across folds), confidence intervals for F1, and McNemar's test between
the designs, with duplicate messages removed before splitting. The results will
be added here and will replace this table.

## Known limitations

- **Single split.** The differences between the designs (about 0.004 accuracy,
  roughly 4 to 5 messages) are within what one split can produce. No design is
  shown to be better than another.
- **Duplicates.** 403 of the 5,574 messages are exact duplicates. A duplicate
  can land in both the training and the test set, so the scores may be optimistic.
- **Scope.** The model is trained and evaluated on one dataset of SMS messages.
  Performance on emails or other kinds of text has not been measured yet and should
  not be assumed to carry over, since emails are longer and structured differently.
- **Saved model.** `models/spam` was saved with the package versions in
  `pyproject.toml`. If it fails to load with other versions, retrain it with `fit`.
- **Image size.** The image is large because TensorFlow is a dependency.
- **Webhook without authentication.** The n8n webhook has no login. Compose publishes n8n on 127.0.0.1 only; add authentication before exposing it.
- **Borderline range.** The 0.2 to 0.8 band is a provisional default and has not been validated against the test set yet.

## Planned

Not yet implemented:

- cross-validation, confidence intervals and a significance test between designs,
  with duplicates removed before splitting
- evaluation on an email corpus (Enron-Spam or the SpamAssassin Public
  Corpus): first a cross-domain test (train on SMS, test on email), then a model
  trained on email data

## Data and credits

Dataset: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/)
(UCI Machine Learning Repository), licensed CC BY 4.0. See the readme file in
`data/sms/` for the authors' details.

The original BSc experiments are in `experiments/original/` and tagged
`v1-experiments`.
