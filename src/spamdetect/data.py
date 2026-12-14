"""Functions that read datasets. Both return (texts, labels)."""
from pathlib import Path

import numpy as np


def load_sms(path):
    """Read the SMS Spam Collection. Every line looks like: label<TAB>message"""
    texts = []
    labels = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            line = line.rstrip("\r\n")
            if line == "":
                continue  # skip empty lines
            label, _, message = line.partition("\t")  # split at the first TAB
            if label not in ("ham", "spam"):
                raise ValueError(f"unexpected label: {label!r}")
            texts.append(message)
            labels.append(1 if label == "spam" else 0)  # spam = 1, normal = 0
    return texts, np.array(labels)


def load_original(folder):
    """Read the original 100 emails: emails.txt and labels.txt (1 = spam)."""
    folder = Path(folder)
    texts = (folder / "emails.txt").read_text(encoding="utf-8").splitlines()
    labels = np.loadtxt(folder / "labels.txt", dtype=int, ndmin=1)
    if len(texts) != len(labels):
        raise ValueError("emails.txt and labels.txt have different lengths")
    return texts, labels