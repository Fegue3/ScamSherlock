"""PREPARAÇÃO (requer Internet): descarrega os recursos para disco.

Só se executa uma vez, antes de trabalhar offline. A aplicação nunca chama este script.

Uso:
    python3 scripts/download_models.py               # todos os LLM candidatos
    python3 scripts/download_models.py qwen2.5-7b    # só um
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Este é o único script autorizado a aceder à rede. Tem de ser definido antes de importar
# config, porque config só ativa o modo offline se a variável ainda não existir.
os.environ["HF_HUB_OFFLINE"] = "0"

import config  # noqa: E402


def download_llm(name: str) -> None:
    from huggingface_hub import hf_hub_download

    spec = config.LLM_MODELS[name]
    if spec.path.is_file():
        print(f"[ok] {name} já existe: {spec.path}")
        return

    spec.path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[..] A descarregar {name} ({spec.repo_id}/{spec.filename})")
    hf_hub_download(repo_id=spec.repo_id, filename=spec.filename, local_dir=spec.path.parent)
    print(f"[ok] {name} guardado em {spec.path}")


def main() -> None:
    requested_names = sys.argv[1:]
    names_to_download = requested_names or list(config.LLM_MODELS)
    for name in names_to_download:
        download_llm(name)


if __name__ == "__main__":
    main()
