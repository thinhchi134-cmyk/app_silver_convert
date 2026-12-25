"""Local Ollama client with a durable response cache.

All model traffic stays on 127.0.0.1 (spec section 23: no external APIs).
Responses are cached under a key that includes the file content hash, page,
region, render settings, model, prompt and template versions, so a rerun with
the same inputs never pays for the same call twice, and any change to prompt,
template, model or render configuration invalidates the cache automatically.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from . import config as cfg


class VlmError(RuntimeError):
    pass


class VlmTimeout(VlmError):
    pass


class OllamaClient:
    def __init__(self, config: cfg.PdfSemanticConfig):
        self.config = config
        self._cache_db: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    # -- cache ------------------------------------------------------------
    def _db(self) -> sqlite3.Connection:
        if self._cache_db is None:
            directory = Path(self.config.cache_dir) / "vlm-cache"
            directory.mkdir(parents=True, exist_ok=True)
            self._cache_db = sqlite3.connect(directory / "responses.sqlite3",
                                             check_same_thread=False)
            self._cache_db.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                " key TEXT PRIMARY KEY, model TEXT NOT NULL, response TEXT NOT NULL,"
                " created REAL NOT NULL)")
        return self._cache_db

    def cached(self, key: str):
        row = self._db().execute(
            "SELECT response FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def store(self, key: str, model: str, value):
        with self._lock:
            self._db().execute(
                "INSERT OR REPLACE INTO responses VALUES (?,?,?,?)",
                (key, model, json.dumps(value, ensure_ascii=False), time.time()))
            self._db().commit()

    # -- calls --------------------------------------------------------------
    def available(self) -> bool:
        from core.ai.llm_policy import llm_enabled
        if not llm_enabled():
            return False
        import requests
        try:
            response = requests.get(cfg.OLLAMA_URL.replace("/generate", "/tags"),
                                    timeout=4)
            return response.status_code == 200
        except Exception:
            return False

    def generate(self, model: str, prompt: str, schema: dict | None,
                 images: list[str] | None = None, *, cache_key: str | None = None,
                 num_predict: int | None = None) -> dict:
        """One structured call. `images` are base64 JPEG strings."""
        from core.ai.llm_policy import llm_enabled
        if not llm_enabled():
            raise VlmError("LLM/VLM đang tắt (SILVER_LLM_ENABLED=0).")
        if cache_key:
            hit = self.cached(cache_key)
            if hit is not None:
                return hit
        import requests
        payload = {
            "model": model, "prompt": prompt, "stream": False, "think": False,
            "options": {"temperature": 0,
                        "num_predict": num_predict or self.config.settings.num_predict},
        }
        if images:
            payload["images"] = images
        if schema is not None:
            payload["format"] = schema
        last_error = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = requests.post(cfg.OLLAMA_URL, json=payload,
                                         timeout=self.config.timeout)
                response.raise_for_status()
                data = json.loads(response.json()["response"])
                if schema is not None and not isinstance(data, dict):
                    raise VlmError(f"Model returned {type(data).__name__}, expected object")
                if cache_key:
                    self.store(cache_key, model, data)
                return data
            except requests.Timeout as error:
                last_error = VlmTimeout(f"Ollama timeout (lần {attempt + 1}): {error}")
            except (requests.RequestException, ValueError, KeyError) as error:
                last_error = VlmError(f"Ollama lỗi: {type(error).__name__}: {error}")
            time.sleep(min(2 ** attempt, 8))
        raise last_error

    def close(self):
        if self._cache_db is not None:
            self._cache_db.close()
            self._cache_db = None
