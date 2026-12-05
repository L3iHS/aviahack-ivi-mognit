"""Optional CPU inference over a local Russian RuBERT-tiny2 checkpoint."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
from pathlib import Path


MODEL_REPO = "Aniemore/rubert-tiny2-russian-emotion-detection"
MODEL_REVISION = "dfa4b656340df459d2754b4531cdd1128e2a8346"
WEIGHTS_SHA256 = "00f4224c5dfe19ae54253a0e9f53d5a47cdad492190399cafca702fdfc4c6cf3"
LABELS = ("neutral", "happiness", "sadness", "enthusiasm", "fear", "anger", "disgust")
MAX_TOKENS = 128
BATCH_SIZE = 32


class RussianEmotionClassifier:
    """Score dialogue text with independent, uncalibrated CEDR-M7 labels."""

    def __init__(self, local_model_dir: str | Path):
        path = Path(local_model_dir).resolve()
        files = ("config.json", "tokenizer.json", "model.safetensors")
        optional_files = ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.txt")
        files += tuple(name for name in optional_files if (path / name).is_file())
        hashes = {}
        for name in files:
            with (path / name).open("rb") as handle:
                hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        if hashes["model.safetensors"] != WEIGHTS_SHA256:
            raise ValueError(f"Expected model.safetensors from {MODEL_REPO}@{MODEL_REVISION}")
        manifest = "\n".join(f"{name} {digest}" for name, digest in sorted(hashes.items()))
        fingerprint = hashlib.sha256(manifest.encode()).hexdigest()
        self.model_id = f"{MODEL_REPO}@{MODEL_REVISION}:sha256:{fingerprint}"

        try:
            import torch
            from transformers import BertForSequenceClassification, BertTokenizerFast
        except ImportError as exc:
            raise RuntimeError("Emotion inference requires CPU PyTorch and transformers") from exc

        self._torch = torch
        self._tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True)
        self._model = BertForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        )
        config = self._model.config
        if config.problem_type != "multi_label_classification" or config.id2label != dict(enumerate(LABELS)):
            raise ValueError(f"Expected the CEDR-M7 multi-label BERT configuration from {MODEL_REPO}")
        self._model.to("cpu")
        self._model.eval()

    def __call__(self, texts: Sequence[str]) -> list[dict[str, float]]:
        results = []
        with self._torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                batch = list(texts[start:start + BATCH_SIZE])
                inputs = self._tokenizer(
                    batch, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
                )
                scores = self._model(**inputs).logits.sigmoid().tolist()
                if len(scores) != len(batch):
                    raise ValueError("Emotion model returned an unexpected batch size")
                results.extend(dict(zip(LABELS, row, strict=True)) for row in scores)
        return results
