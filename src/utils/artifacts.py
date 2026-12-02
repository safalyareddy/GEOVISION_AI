"""
GeoVision AI — Serving-artifact resolver (torch-free).

The production app serves three self-contained ONNX graphs listed in src/serving_artifacts.json
(two segmentation models and the domain-screener feature extractor). Each is resolved from, in order:

1. $GEOVISION_ARTIFACT_DIR/<file>
2. build/serving_artifacts/<file>      (written by scripts/export_serving_artifacts.py)
3. Hugging Face Hub <repo>@<pinned revision>/<path>  (only when a revision is pinned)

A file is used only if its SHA-256 matches the manifest. Anything else raises ArtifactError, so the
app never runs an unverified graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "src" / "serving_artifacts.json"
LOCAL_DIR = ROOT / "build" / "serving_artifacts"


class ArtifactError(RuntimeError):
    pass


_lock = threading.Lock()
_resolved: Dict[str, Path] = {}


def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(name: str) -> Path:
    """Local path of a hash-verified artifact (downloading it from the pinned revision if needed)."""
    with _lock:
        if name in _resolved:
            return _resolved[name]
        m = manifest()
        if name not in m["artifacts"]:
            raise ArtifactError(f"Unknown serving artifact '{name}'.")
        spec = m["artifacts"][name]
        tried = []
        candidates = []
        if os.getenv("GEOVISION_ARTIFACT_DIR"):
            candidates.append(Path(os.environ["GEOVISION_ARTIFACT_DIR"]) / spec["file"])
        candidates.append(LOCAL_DIR / spec["file"])
        for c in candidates:
            if c.is_file():
                if sha256_file(c) == spec["sha256"]:
                    _resolved[name] = c
                    return c
                tried.append(f"{c} (hash mismatch)")
        hub = m.get("hub", {})
        if hub.get("revision"):
            try:
                from huggingface_hub import hf_hub_download
                p = Path(hf_hub_download(hub["repo"], f"{hub['path_prefix']}{spec['file']}", revision=hub["revision"]))
            except Exception as e:
                raise ArtifactError(f"Could not download '{spec['file']}' from {hub['repo']}@{hub['revision'][:7]}: "
                                    f"{type(e).__name__}: {e}") from e
            if sha256_file(p) != spec["sha256"]:
                raise ArtifactError(f"Downloaded '{spec['file']}' failed SHA-256 verification.")
            _resolved[name] = p
            return p
        raise ArtifactError(f"Serving artifact '{spec['file']}' not found or not verified. Tried: {tried or candidates}. "
                            "Build it with scripts/export_serving_artifacts.py or pin a Hugging Face revision.")
