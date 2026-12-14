import numpy as np
import pytest

from spamdetect.model import ARCHITECTURES, SpamClassifier

SPAM_TEXT = "Win a free prize, call now to claim your cash"
HAM_TEXT = "See you at lunch tomorrow, thanks for your help"


def test_probabilities_are_between_0_and_1(classifier):
    probabilities = classifier.predict_proba([SPAM_TEXT, HAM_TEXT])
    assert probabilities.shape == (2,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_spam_scores_higher_than_normal_message(classifier):
    spam_score, ham_score = classifier.predict_proba([SPAM_TEXT, HAM_TEXT])
    assert spam_score > ham_score


def test_predict_returns_only_0_and_1(classifier):
    predictions = classifier.predict([SPAM_TEXT, HAM_TEXT])
    assert set(predictions) <= {0, 1}


def test_threshold_changes_the_decision(classifier):
    # With a threshold above 1 nothing can be spam, with 0 everything is.
    assert classifier.predict([SPAM_TEXT], threshold=1.1)[0] == 0
    assert classifier.predict([HAM_TEXT], threshold=0.0)[0] == 1


def test_saved_model_gives_same_predictions_after_loading(classifier, model_folder):
    loaded = SpamClassifier.load(model_folder)
    texts = [SPAM_TEXT, HAM_TEXT]
    assert np.allclose(classifier.predict_proba(texts), loaded.predict_proba(texts))


def test_untrained_model_refuses_to_predict():
    with pytest.raises(RuntimeError):
        SpamClassifier().predict_proba(["hello"])


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        SpamClassifier(arch="does_not_exist")


def test_all_four_architectures_are_defined():
    assert set(ARCHITECTURES) == {"relu_2", "relu_3", "tanh_2", "tanh_3"}