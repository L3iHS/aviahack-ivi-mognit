from contextlib import nullcontext
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ivi_agent import emotion_model


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"mock checkpoint")
    return tmp_path


def test_rejects_wrong_weights(checkpoint):
    with pytest.raises(ValueError, match="Expected model.safetensors"):
        emotion_model.RussianEmotionClassifier(checkpoint)


def test_cpu_classifies_in_order_with_independent_labels(checkpoint, monkeypatch):
    monkeypatch.setattr(emotion_model, "WEIGHTS_SHA256", hashlib.sha256(b"mock checkpoint").hexdigest())
    monkeypatch.setattr(emotion_model, "BATCH_SIZE", 2)
    tokenizer = Mock(side_effect=lambda batch, **options: {"examples": batch})
    logits = Mock()
    logits.sigmoid.return_value.tolist.side_effect = [
        [[0.1] * 7, [0.2] * 7], [[0.3] * 7]
    ]
    model = Mock(return_value=SimpleNamespace(logits=logits))
    model.config = SimpleNamespace(problem_type="multi_label_classification",
                                   id2label=dict(enumerate(emotion_model.LABELS)))
    load_tokenizer = Mock(return_value=tokenizer)
    load_model = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        BertTokenizerFast=SimpleNamespace(from_pretrained=load_tokenizer),
        BertForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
    ))

    classifier = emotion_model.RussianEmotionClassifier(checkpoint)
    results = classifier(["Первая реплика", "Вторая реплика", "Третья реплика"])

    assert results == [dict.fromkeys(emotion_model.LABELS, score) for score in (0.1, 0.2, 0.3)]
    assert classifier([]) == []
    load_tokenizer.assert_called_once_with(checkpoint, local_files_only=True)
    load_model.assert_called_once_with(checkpoint, local_files_only=True, use_safetensors=True)
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once_with()
    assert logits.sigmoid.call_count == 2
    assert tokenizer.call_args_list[0].args[0] == ["Первая реплика", "Вторая реплика"]
    assert tokenizer.call_args_list[1].args[0] == ["Третья реплика"]
    assert classifier.model_id.startswith(f"{emotion_model.MODEL_REPO}@{emotion_model.MODEL_REVISION}:sha256:")
    (checkpoint / "tokenizer.json").write_text('{"changed": true}')
    assert emotion_model.RussianEmotionClassifier(checkpoint).model_id != classifier.model_id
