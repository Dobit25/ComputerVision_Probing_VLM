"""Registry for dual-encoder models used by the cosine classifier."""

from typing import Any, Protocol


class ModelAdapter(Protocol):
    preprocess: Any
    embedding_dim: int
    metadata: dict

    def encode_images(self, images: Any) -> Any: ...
    def encode_texts(self, texts: list[str]) -> Any: ...


def validate_model_config(config):
    from .clip_vit import validate_config
    validate_config(config)


def load_model(root, config, device) -> ModelAdapter:
    from .clip_vit import ClipViT
    return ClipViT(root, config, device)
