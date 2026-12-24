"""Modèles locaux de MaintDoc."""
import os


class Settings:
    text_embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    clip_model = "openai/clip-vit-base-patch32"
    caption_model = "Salesforce/blip-image-captioning-base"
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
