"""PREPARAÇÃO (requer Internet): descarrega os recursos para disco.

Só se executa uma vez, antes de trabalhar offline. A aplicação nunca chama este script.

Uso:
    python3 -m scripts.setup.download_models               # todos os LLM candidatos
    python3 -m scripts.setup.download_models qwen2.5-7b    # só um
"""

import os
import sys

# Este é o único script autorizado a aceder à rede. Tem de ser definido antes de importar
# config, porque config só ativa o modo offline se a variável ainda não existir.
os.environ["HF_HUB_OFFLINE"] = "0"

import config  # noqa: E402  (tem de vir depois da variável acima)


def download_file(repo_id: str, filename: str) -> None:
    from huggingface_hub import hf_hub_download

    target_path = config.LLM_DIR / filename
    if target_path.is_file():
        print(f"[ok] já existe: {target_path.name}")
        return

    config.LLM_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[..] A descarregar {repo_id}/{filename}")
    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=config.LLM_DIR)
    print(f"[ok] guardado em {target_path}")


def download_llm(name: str) -> None:
    spec = config.LLM_MODELS[name]
    download_file(spec.repo_id, spec.filename)
    if spec.vision_projector_filename is not None:
        download_file(spec.repo_id, spec.vision_projector_filename)



def main() -> None:
    requested_names = sys.argv[1:]
    names_to_download = requested_names or list(config.LLM_MODELS)
    for name in names_to_download:
        download_llm(name)


if __name__ == "__main__":
    main()
