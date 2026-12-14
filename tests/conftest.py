"""Shared test setup (pytest loads this file automatically).

The tests train a tiny model on a few made-up messages. That takes seconds and
does not depend on the real dataset or on the model saved in models/spam.
"""
import pytest
from fastapi.testclient import TestClient

from spamdetect import api
from spamdetect.model import SpamClassifier

SPAM = [
    "WINNER! You have won a free prize, call now to claim",
    "Free entry to win cash, text WIN to 80082 now",
    "URGENT: your account is suspended, click here to claim your reward",
    "Congratulations, you won a free holiday, call now",
    "Claim your free gift card now, limited offer, click here",
    "You have been selected for a cash prize, reply now",
    "Free ringtone, text STOP to cancel, win a prize today",
    "Urgent! Call now to claim your free reward",
    "Win a free iPhone, click here to claim your prize",
    "Limited offer: free cash bonus, text now to win",
]
HAM = [
    "Are we still meeting for lunch tomorrow?",
    "Can you send me the report by tonight?",
    "I will be home late, start dinner without me",
    "Thanks for your help with the project yesterday",
    "See you at the gym after work",
    "Do you want to watch a movie this weekend?",
    "Please call me when you get this message",
    "The meeting moved to three o'clock, see you there",
    "Happy birthday, hope you have a great day",
    "Let me know if you need anything from the shop",
]


@pytest.fixture(scope="session")
def tiny_data():
    texts = SPAM + HAM
    labels = [1] * len(SPAM) + [0] * len(HAM)
    return texts, labels


@pytest.fixture(scope="session")
def classifier(tiny_data):
    """A small trained model, created once for the whole test run."""
    texts, labels = tiny_data
    clf = SpamClassifier(arch="relu_2", max_features=200, epochs=40, batch_size=4)
    return clf.fit(texts, labels)


@pytest.fixture(scope="session")
def model_folder(classifier, tmp_path_factory):
    """The trained model saved to a temporary folder."""
    folder = tmp_path_factory.mktemp("model")
    classifier.save(folder)
    return folder


@pytest.fixture
def client(model_folder, monkeypatch):
    """A test client for the API, using the tiny model instead of models/spam."""
    monkeypatch.setattr(api, "MODEL_FOLDER", str(model_folder))
    api.get_classifier.cache_clear()
    yield TestClient(api.app)
    api.get_classifier.cache_clear()