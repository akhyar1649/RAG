from __future__ import annotations

import os
import re
import time
from typing import List

from google import genai
from google.genai import types
from google.genai import errors as genai_errors

from rag_pdf.settings import API_VERSION, EMBED_MODEL, EMBED_RPM


class GeminiEmbedder:
    def __init__(self, model: str | None = None, rpm: int | None = None) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version=API_VERSION),
        )
        model_name = model or EMBED_MODEL
        self.model = model_name.replace("models/", "")
        rpm_value = EMBED_RPM if rpm is None else rpm
        self._min_interval = 60.0 / rpm_value if rpm_value > 0 else 0.0
        self._last_request = 0.0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> List[float]:
        if not text:
            return []
        embeddings = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return embeddings[0] if embeddings else []

    def _embed_batch(self, texts: List[str], task_type: str) -> List[List[float]]:
        config = {"task_type": task_type} if task_type else None
        contents = [self._as_content(text) for text in texts]
        self._throttle()
        response = self._request_embed(contents, config)
        output = self._extract_embeddings(response)
        if len(output) != len(texts):
            return [self._embed_single(text, task_type) for text in texts]
        return output

    def _embed_single(self, text: str, task_type: str) -> List[float]:
        config = {"task_type": task_type} if task_type else None
        self._throttle()
        response = self._request_embed(self._as_content(text), config)
        embeddings = self._extract_embeddings(response)
        return embeddings[0] if embeddings else []

    @staticmethod
    def _as_content(text: str) -> types.Content:
        return types.Content(parts=[types.Part(text=text)])

    def _request_embed(self, contents, config):
        max_retries = 3
        attempt = 0
        while True:
            self._throttle()
            try:
                return self.client.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except genai_errors.ClientError as exc:
                message = str(exc)
                if "RESOURCE_EXHAUSTED" not in message and "429" not in message:
                    raise
                attempt += 1
                if attempt > max_retries:
                    raise
                wait = self._parse_retry_delay(message) or 60.0
                time.sleep(wait)

    def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        now = time.monotonic()
        wait = self._min_interval - (now - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    @staticmethod
    def _parse_retry_delay(message: str) -> float | None:
        match = re.search(r"retry in ([0-9.]+)s", message)
        if match:
            return float(match.group(1))
        match = re.search(r"retryDelay': '([0-9.]+)s'", message)
        if match:
            return float(match.group(1))
        return None

    @staticmethod
    def _extract_embeddings(response) -> List[List[float]]:
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None and isinstance(response, dict):
            embeddings = response.get("embeddings")

        if not embeddings:
            embedding = getattr(response, "embedding", None)
            if embedding is None and isinstance(response, dict):
                embedding = response.get("embedding")
            embeddings = [embedding] if embedding is not None else []

        if not embeddings:
            return []

        output: List[List[float]] = []
        for embedding in embeddings:
            if isinstance(embedding, dict):
                values = embedding.get("values", [])
            else:
                values = getattr(embedding, "values", [])
            output.append(values or [])

        return output
