import hashlib
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class ProvenanceCache:
    """Cache for model's first-token outputs.

    Cache files are keyed by a SHA-256 hash of the model key (name and revision), prompts, and a fingerprint (padding type, dtype).
    """

    cache_dir: str
    fingerprint: str

    def __init__(self, cache_dir: str, fingerprint: str = "") -> None:
        self.cache_dir = cache_dir
        self.fingerprint = fingerprint
        os.makedirs(cache_dir, exist_ok=True)

    def _key(self, model_name: str, prompts: list[str]) -> str:
        content = "\n".join([model_name, self.fingerprint, *prompts])
        return hashlib.sha256(content.encode()).hexdigest()

    def _path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.pt")

    def save(self, model_name: str, prompts: list[str], tokens: list[str]) -> None:
        """Store model's first tokens for this prompt set."""
        key = self._key(model_name, prompts)
        path = self._path(key)
        torch.save(
            {
                "model_name": model_name,
                "fingerprint": self.fingerprint,
                "prompts": prompts,
                "tokens": tokens,
            },
            path,
        )
        logger.info(f"Cache saved: {model_name!r} to {path}")

    def load(self, model_name: str, prompts: list[str]) -> Optional[list[str]]:
        """Return cached first tokens, or None on a miss."""
        key = self._key(model_name, prompts)
        path = self._path(key)
        if not os.path.exists(path):
            return None
        data = torch.load(path, weights_only=False)
        logger.info(f"Cache hit: {model_name!r} from {path}")
        return data["tokens"]
