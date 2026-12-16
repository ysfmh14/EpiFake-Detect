"""Disk cache for LLM responses + hashing helpers."""
import os
import hashlib
import pickle

import numpy as np

from . import config as cfg


class Cache:
    def __init__(self, path):
        self.path = path
        self.d = {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.d = pickle.load(f)
            print(f"Cache chargé : {len(self.d)} entrées")

    def __contains__(self, key):
        return key in self.d

    def get(self, key, default=None):
        return self.d.get(key, default)

    def set(self, key, value):
        self.d[key] = value

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "wb") as f:
            pickle.dump(self.d, f)


cache = Cache(cfg.CACHE_FILE)


def md5(text):
    return hashlib.md5(str(text).strip().encode("utf-8")).hexdigest()


def text_id(text):
    """Stable identifier of a text; None if empty or NaN."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = str(text).strip()
    return md5(text) if text else None
