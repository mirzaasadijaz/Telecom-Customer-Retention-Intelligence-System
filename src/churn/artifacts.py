"""Save and load the model without pickle.

skops refuses any type that is not explicitly trusted, and the SHA-256 in
metadata.json catches a swapped or corrupted file before it is parsed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import skops.io as sio
from sklearn.pipeline import Pipeline

from .config import path_for


class ArtifactError(RuntimeError):
    """The model artifact is missing, altered or not trusted."""


@dataclass(frozen=True)
class ModelBundle:
    pipeline: Pipeline
    metadata: dict

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_bundle(
    pipeline: Pipeline, metadata: dict, model_path: Path | None = None,
    metadata_path: Path | None = None,
) -> None:
    model_path = model_path or path_for("model")
    metadata_path = metadata_path or path_for("metadata")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(pipeline, model_path)
    metadata = {**metadata, "model_sha256": _sha256(model_path)}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_bundle(model_path: Path | None = None, metadata_path: Path | None = None) -> ModelBundle:
    model_path = model_path or path_for("model")
    metadata_path = metadata_path or path_for("metadata")
    if not model_path.exists() or not metadata_path.exists():
        raise ArtifactError("No trained model found. Run: python scripts/train.py")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if _sha256(model_path) != metadata.get("model_sha256"):
        raise ArtifactError("The model file does not match the checksum in metadata.json.")
    untrusted = sio.get_untrusted_types(file=model_path)
    if untrusted:
        raise ArtifactError(f"The model file contains untrusted types: {', '.join(untrusted)}")
    return ModelBundle(sio.load(model_path, trusted=[]), metadata)
