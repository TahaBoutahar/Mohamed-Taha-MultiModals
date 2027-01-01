"""Start a single MaintDoc service with a provider selected by the operator."""
import argparse
from getpass import getpass
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description="MaintDoc")
    parser.add_argument("service", choices=["1", "2", "3", "api"])
    parser.add_argument("--provider", choices=["ollama", "openai"])
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    provider = args.provider or input("Provider [ollama/openai] (default ollama): ").strip().lower() or "ollama"
    if provider not in ("ollama", "openai"):
        parser.error("Choose ollama or openai")
    os.environ["MAINTDOC_PROVIDER"] = provider
    if provider == "openai":
        print("OpenAI receives processed text, images and questions. API charges may apply.", flush=True)
        if not os.getenv("OPENAI_API_KEY_FILE") and not os.getenv("OPENAI_API_KEY"):
            if not sys.stdin.isatty():
                parser.error("Set OPENAI_API_KEY_FILE or use an interactive terminal")
            os.environ["OPENAI_API_KEY"] = getpass("OpenAI API key (hidden): ").strip()
        from maintdoc.part1.cloud import api_key, ProviderError
        try:
            api_key()
        except ProviderError as exc:
            parser.error(str(exc))
    else:
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ.pop("OPENAI_API_KEY_FILE", None)
    if args.service == "api":
        os.environ["MAINTDOC_ACCESS"] = "oidc"
        command = ["uvicorn", "maintdoc.part4.backend:app", "--host", "127.0.0.1",
                   "--port", "8020", "--workers", "1"]
    else:
        command = ["streamlit", "run", f"app_part{args.service}.py",
                   "--server.port", "850" + args.service]
    os.execv(sys.executable, [sys.executable, "-m", *command])


if __name__ == "__main__":
    main()
