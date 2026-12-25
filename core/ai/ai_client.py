"""Gọi VLM qua Ollama trên máy chạy Silver."""

import json
from core.ai.llm_policy import require_llm
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

DEFAULT_MODEL = "qwen3.5:4b"

# chặn redirect HTTP để đảm bảo chỉ gọi Ollama local, không gọi Ollama cloud.
class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

# Client Ollama để gọi VLM local, không hỗ trợ Ollama cloud. Kiểm tra model local, gọi API Ollama để tạo caption cho ảnh, và giải phóng model khi xong.
class OllamaClient:
    def __init__(self, model):
        if model.casefold().endswith("-cloud") or ":cloud" in model.casefold():
            raise ValueError("Chọn model Ollama chạy cục bộ.")
        self.model = model
        self.opener = build_opener(ProxyHandler({}), LocalOnly())
        # Kiểm tra model local và khả năng của nó.
    def request(self, path, payload=None, timeout=10):
        require_llm()
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request("http://127.0.0.1:11434" + path, data=data, headers={"Content-Type": "application/json"})# up lên server Ollama local trên máy hiện tại.
        with self.opener.open(request, timeout=timeout) as response:
            return json.load(response)

    def check(self, *, vision=True):
        tags = self.request("/api/tags").get("models", [])
        tag = self.model if ":" in self.model else self.model + ":latest"
        entry = next((entry for entry in tags if entry.get("name") == tag), None)
        if not entry or entry.get("remote_model") or entry.get("remote_host") or not entry.get("size"):
            raise ValueError(f"Chưa có model local {tag}. Dùng ollama pull {tag}.")
        capabilities = self.request("/api/show", {"model": tag}).get("capabilities", [])
        if vision and "vision" not in capabilities:
            raise ValueError(f"Model {tag} không hỗ trợ ảnh.")
        return entry["digest"], "thinking" in capabilities

    def caption(self, prompt, image, schema, thinking, *, system_prompt):
        payload = {
            "model": self.model, "stream": False, "format": schema,
            "keep_alive": "5m",
            "options": {"temperature": 0, "num_predict": 240, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt, "images": [image]},
            ],
        }
        if thinking:
            payload["think"] = False
        return self.request("/api/chat", payload, timeout=120)

    def unload(self):
        self.request("/api/generate", {"model": self.model, "keep_alive": 0, "stream": False})
