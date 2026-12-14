import numpy as np
import pytest

from spamdetect.data import load_original, load_sms


def test_load_sms_reads_labels_and_texts(tmp_path):
    file = tmp_path / "sms.txt"
    file.write_text("ham\tSee you later\nspam\tWIN a prize now\n", encoding="utf-8")
    texts, labels = load_sms(file)
    assert texts == ["See you later", "WIN a prize now"]
    assert list(labels) == [0, 1]


def test_load_sms_skips_empty_lines(tmp_path):
    file = tmp_path / "sms.txt"
    file.write_text("ham\tHello\n\nspam\tFree cash\n\n", encoding="utf-8")
    texts, _ = load_sms(file)
    assert len(texts) == 2


def test_load_sms_rejects_unknown_label(tmp_path):
    file = tmp_path / "sms.txt"
    file.write_text("maybe\tHello\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_sms(file)


def test_load_original_reads_both_files(tmp_path):
    (tmp_path / "emails.txt").write_text("Hello there\nFree prize\n", encoding="utf-8")
    (tmp_path / "labels.txt").write_text("0\n1\n", encoding="utf-8")
    texts, labels = load_original(tmp_path)
    assert texts == ["Hello there", "Free prize"]
    assert np.array_equal(labels, [0, 1])


def test_load_original_rejects_length_mismatch(tmp_path):
    (tmp_path / "emails.txt").write_text("Hello\nFree prize\n", encoding="utf-8")
    (tmp_path / "labels.txt").write_text("0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_original(tmp_path)