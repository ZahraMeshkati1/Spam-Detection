
from spamdetect import api

SPAM_TEXT = "Win a free prize, call now to claim your cash"
HAM_TEXT = "See you at lunch tomorrow, thanks for your help"


def post_text(client, text):
    return client.post("/predict", json={"text": text})


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_probability_and_verdict(client):
    response = post_text(client, SPAM_TEXT)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"spam_probability", "is_spam"}
    assert 0 <= body["spam_probability"] <= 1
    # Compare with a fixed 0.5, not api.THRESHOLD, so a changed threshold is caught.
    assert body["is_spam"] == (body["spam_probability"] > 0.5)


def test_spam_scores_higher_than_normal_message(client):
    spam = post_text(client, SPAM_TEXT).json()["spam_probability"]
    ham = post_text(client, HAM_TEXT).json()["spam_probability"]
    assert spam > ham


def test_empty_text_is_rejected(client):
    assert post_text(client, "").status_code == 422


def test_whitespace_only_text_is_rejected(client):
    assert post_text(client, "   ").status_code == 422


def test_missing_text_field_is_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_too_long_text_is_rejected(client):
    assert post_text(client, "a" * 5001).status_code == 422


def test_missing_model_gives_503(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_FOLDER", str(tmp_path / "no_model_here"))
    api.get_classifier.cache_clear()
    response = post_text(client, "hello")
    assert response.status_code == 503
    assert "fit" in response.json()["detail"]