"""The spam model.

TF-IDF turns each text into numbers (which words appear and how much they weigh,
but not their order). A neural network then classifies those numbers.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow import keras

# The four network designs from the original project.
# name: (size of each hidden layer, activation function)
ARCHITECTURES = {
    "relu_2": ((32, 16), "relu"),
    "relu_3": ((64, 32, 16), "relu"),
    "tanh_2": ((32, 16), "tanh"),
    "tanh_3": ((64, 32, 16), "tanh"),
}


def build_network(input_size, arch_name):
    """Build the neural network for one of the four designs."""
    layer_sizes, activation = ARCHITECTURES[arch_name]
    model = keras.Sequential()
    model.add(keras.Input(shape=(input_size,)))
    for size in layer_sizes:
        model.add(keras.layers.Dense(size, activation=activation))
    model.add(keras.layers.Dense(1, activation="sigmoid"))  # output: P(spam), 0 to 1
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


class SpamClassifier:
    """Usage: clf = SpamClassifier().fit(texts, labels); clf.predict(new_texts)"""

    def __init__(self, arch="relu_2", max_features=5000, epochs=20, batch_size=32):
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture: {arch!r}")
        self.arch = arch
        self.max_features = max_features  # how many words TF-IDF keeps
        self.epochs = epochs  
        self.batch_size = batch_size  # how many emails per training step
        self.vectorizer = None  # set by fit() or load()
        self.model = None  # set by fit() or load()

    def fit(self, texts, labels):
        """Train on texts and labels (1 = spam, 0 = normal)."""
        keras.utils.set_random_seed(42)  # same result on every run

        # 1. Text -> numbers. Fitted on the training texts only, so nothing
        #    from the test emails leaks into the model.
        self.vectorizer = TfidfVectorizer(max_features=self.max_features)
        features = self.vectorizer.fit_transform(texts).toarray().astype("float32")

        # 2. Train the neural network on those numbers.
        self.model = build_network(features.shape[1], self.arch)
        self.model.fit(
            features, np.asarray(labels),
            epochs=self.epochs, batch_size=self.batch_size, verbose=0,
        )
        return self

    def predict_proba(self, texts):
        """For each text: the probability that it is spam (0 to 1)."""
        if self.model is None:
            raise RuntimeError("model is not trained: call fit() or load() first")
        features = self.vectorizer.transform(texts).toarray().astype("float32")
        return self.model.predict(features, verbose=0).ravel()

    def predict(self, texts, threshold=0.5):
        """For each text: 1 if probability > threshold (spam), else 0."""
        return (self.predict_proba(texts) > threshold).astype(int)

    def save(self, folder):
        """Store the vectorizer, the network and the settings in a folder."""
        if self.model is None:
            raise RuntimeError("nothing to save: model is not trained")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, folder / "vectorizer.joblib")
        self.model.save(folder / "model.keras")
        settings = {"arch": self.arch, "max_features": self.max_features}
        (folder / "config.json").write_text(json.dumps(settings))

    @classmethod
    def load(cls, folder):
        """Create a ready-to-use classifier from a folder made by save()."""
        folder = Path(folder)
        settings = json.loads((folder / "config.json").read_text())
        clf = cls(arch=settings["arch"], max_features=settings["max_features"])
        clf.vectorizer = joblib.load(folder / "vectorizer.joblib")
        clf.model = keras.models.load_model(folder / "model.keras")
        return clf