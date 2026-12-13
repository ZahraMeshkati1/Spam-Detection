"""The web API: send a message in, get the spam probability out."""
import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from spamdetect.model import SpamClassifier

# Where the saved model lives. Can be changed with an environment variable.
MODEL_FOLDER = os.environ.get("SPAM_MODEL_DIR", "models/spam")
THRESHOLD = 0.5  # probability above this counts as spam

app = FastAPI(title="Spam detection API") #Intantiation -> Creat a web API application.

""" Following two Pydantic classes establish the API contract: 
    the expected structure of communication between the client and the server."""

class PredictRequest(BaseModel):
    """What the client must send: {"text": "..."}"""

    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=5000)


class PredictResponse(BaseModel):
    """What the API sends back."""

    spam_probability: float
    is_spam: bool



@lru_cache
def get_classifier():
    """Load the saved model the first time it is needed, then reuse it."""
    return SpamClassifier.load(MODEL_FOLDER)


@app.get("/health")
def health():
    """Tells a client (or Docker, or n8n) that the server is running."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Return the probability that the given text is spam."""
    try:
        classifier = get_classifier()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail=f"No trained model in {MODEL_FOLDER!r}. Run 'fit' first.",
        ) from None
    probability = float(classifier.predict_proba([request.text])[0])
    return PredictResponse(
        spam_probability=probability, is_spam=probability > THRESHOLD
    )