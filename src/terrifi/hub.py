"""TerriFi's released files: downloaded once from the Hugging Face Hub and checked.

The file is cached by `huggingface_hub` (`~/.cache/huggingface` unless `$HF_HOME` says otherwise),
and its SHA-256 is checked against the one recorded here before it is used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

REPOSITORY = "MVRL/Terrifi"  # the Hugging Face model repository
FILENAME = "terrifi-v1.safetensors"
SHA256 = "71e63a461f220fefcfaa64ab298772cef80b3f9f894b08ddb47dc32974c56e01"
MODELS = {  # name: (file, sha256)
    "terrifi": (FILENAME, SHA256),
    # TerriFi-Plus: 985,730 territories (people weight 0.9), MP-16 + OSV-5M photos, climate
    "terrifi-plus": ("terrifi-plus-v1.safetensors",
                     "6e80d3fe3e458fb5c3b85a67f7491a2d801929732ff9fe69d590a71fee95c4fb"),
}
# the training chips' per-feature mean and SD: new chips' scale for a local update
# (`terrifi.update.standardized`); both models' satellite layers were fit on the same chips
STANDARDIZATION = ("satellite-standardization-v1.safetensors",
                   "4f5fdb0a087974d80c1e0e91c45d9b66d2bd0c0819c6e4c901717b7b8ca537f0")


def weights(repository: str = REPOSITORY, filename: str = FILENAME, sha256: str = SHA256) -> Path:
    """The local path of the released weights, downloaded if needed and checked."""
    from huggingface_hub import hf_hub_download

    if sha256 is None:
        raise ValueError(f"{filename} is not released yet")

    path = Path(hf_hub_download(repository, filename))
    found = file_sha256(path)
    if found != sha256:
        raise ValueError(f"{path}: sha256 {found}, expected {sha256}; delete it and download again")
    return path


def file_sha256(path: Path) -> str:
    """A file's SHA-256, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()
