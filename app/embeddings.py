import asyncio
from functools import lru_cache

import requests
from langchain_core.embeddings import Embeddings

from app.config.settings import get_settings

EMBEDDING_DIMENSIONS = 384
OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"


class OpenRouterEmbeddings(Embeddings):
    def __init__(self, model: str, api_key: str, dimensions: int = EMBEDDING_DIMENSIONS):
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")
        self.model = model
        self.api_key = api_key
        self.dimensions = dimensions

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            OPENROUTER_EMBEDDINGS_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "input": texts,
                "dimensions": self.dimensions,
            },
            timeout=30,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        vectors = [item["embedding"] for item in data]

        for vector in vectors:
            if len(vector) != self.dimensions:
                raise ValueError(
                    f"Expected {self.dimensions} dimensions, got {len(vector)}. "
                    "The model may not support the 'dimensions' parameter."
                )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed(texts)


@lru_cache
def _get_embeddings_model() -> OpenRouterEmbeddings:
    settings = get_settings()
    return OpenRouterEmbeddings(
        model=settings.openrouter_embedding_model,
        api_key=settings.openrouter_api_key,
    )


def _embed_sync(text: str) -> list[float]:
    return _get_embeddings_model().embed_query(text)


async def warmup_embeddings() -> None:
    """Kept so old imports don't break. Nothing to load for a hosted API."""
    return None


async def generate_embedding(text: str) -> list[float]:
    """Generate an embedding vector using the OpenRouter embeddings API."""
    try:
        return await asyncio.to_thread(_embed_sync, text)
    except Exception as exc:
        raise RuntimeError(f"OpenRouter embedding failed: {exc}") from exc