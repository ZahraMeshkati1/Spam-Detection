"""Command line tool.

    python -m spamdetect.train compare --data data/sms/SMSSpamCollection
    python -m spamdetect.train fit --data data/sms/SMSSpamCollection --arch relu_2

--data can be a file (SMS Spam Collection) or a folder with emails.txt + labels.txt.
"""
import argparse
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from spamdetect.data import load_original, load_sms
from spamdetect.model import ARCHITECTURES, SpamClassifier


def load_data(path):
    """A folder -> the original dataset, a file -> the SMS dataset."""
    if Path(path).is_dir():
        return load_original(path)
    return load_sms(path)


def compare(texts, labels, epochs, batch_size):
    """Train all four designs on 80% of the data, test on the other 20%."""
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"train={len(train_texts)} test={len(test_texts)}")
    print(f"{'design':<8} {'accuracy':>8} {'F1':>6}")
    for arch in ARCHITECTURES:
        clf = SpamClassifier(arch=arch, epochs=epochs, batch_size=batch_size)
        clf.fit(train_texts, train_labels)
        predicted = clf.predict(test_texts)
        accuracy = accuracy_score(test_labels, predicted)
        f1 = f1_score(test_labels, predicted)
        print(f"{arch:<8} {accuracy:>8.3f} {f1:>6.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["compare", "fit"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--arch", choices=list(ARCHITECTURES), default="relu_2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default="models/spam")
    args = parser.parse_args()

    texts, labels = load_data(args.data)

    if args.command == "compare":
        compare(texts, labels, args.epochs, args.batch_size)
    else:  # fit: train on ALL data and save the model
        clf = SpamClassifier(args.arch, epochs=args.epochs, batch_size=args.batch_size)
        clf.fit(texts, labels)
        clf.save(args.out)
        print(f"saved {args.arch} model to {args.out}")


if __name__ == "__main__":
    main()