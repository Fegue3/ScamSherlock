"""PREPARAÇÃO (requer Internet): descarrega os recursos para disco.

Só se executa uma vez, antes de trabalhar offline. A aplicação nunca chama este script.

Uso:
    python3 -m scripts.setup.download_models               # todos (os LLM candidatos e o modelo de embeddings)
    python3 -m scripts.setup.download_models qwen2.5-7b    # só um
"""

import os
import sys

# Este é o único script autorizado a aceder à rede. Tem de ser definido antes de importar
# config, porque config só ativa o modo offline se a variável ainda não existir.
os.environ["HF_HUB_OFFLINE"] = "0"

import config  # noqa: E402  (tem de vir depois da variável acima)


DOWNLOADABLE_MODELS = {**config.LLM_MODELS, config.EMBEDDING_MODEL_NAME: config.EMBEDDING_MODEL}


def download_model(spec: config.LLMModelSpec) -> None:
    from huggingface_hub import hf_hub_download

    if spec.path.is_file():
        print(f"[ok] já existe: {spec.filename}")
        return

    spec.directory.mkdir(parents=True, exist_ok=True)
    print(f"[..] A descarregar {spec.repo_id}/{spec.filename}")
    hf_hub_download(repo_id=spec.repo_id, filename=spec.filename, local_dir=spec.directory)
    print(f"[ok] guardado em {spec.path}")


def main() -> None:
    requested_names = sys.argv[1:]
    names_to_download = requested_names or list(DOWNLOADABLE_MODELS)
    for name in names_to_download:
        download_model(DOWNLOADABLE_MODELS[name])


if __name__ == "__main__":
    main()
