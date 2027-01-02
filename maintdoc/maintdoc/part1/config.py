"""Modèles locaux de MaintDoc."""
import os
from importlib.util import find_spec


def missing_ml_packages(*, clip=False):
    modules = ["torch", "transformers", "sentencepiece"]
    if clip:
        modules.append("sentence_transformers")
    return [name for name in modules if find_spec(name) is None]


class Settings:
    text_embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    clip_model = "openai/clip-vit-base-patch32"
    caption_model = "Salesforce/blip-image-captioning-base"
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


# One choice per process, shared by the index and all inference calls.
PROVIDER = os.getenv("MAINTDOC_PROVIDER", "ollama").strip().lower()
if PROVIDER not in {"ollama", "openai"}:
    raise ValueError("MAINTDOC_PROVIDER doit être ollama ou openai.")
CLOUD = PROVIDER == "openai"
EMBEDDINGS = "openai" if CLOUD else os.getenv("MAINTDOC_EMBEDDINGS", "ollama")
if not CLOUD and EMBEDDINGS not in {"ollama", "clip"}:
    raise ValueError("MAINTDOC_EMBEDDINGS doit être ollama ou clip.")
if EMBEDDINGS == "clip" and missing_ml_packages(clip=True):
    raise RuntimeError("Profil CLIP incomplet — python -m pip install -r requirements_clip.txt")
PROVIDER_LABEL = "OpenAI" if CLOUD else "Ollama"
