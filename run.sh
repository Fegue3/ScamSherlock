#!/usr/bin/env bash
# ScamSherlock de ponta a ponta: instala, descarrega os modelos, testa e abre a interface.
# Cada passo vê se já está feito e salta-o, por isso correr outra vez é rápido.
#
#   ./run.sh                 tudo (a 1.ª vez precisa de Internet: ~9 GB de modelos)
#   PYTHON=python3.12 ./run.sh   outro interpretador
#
# Depois da 1.ª vez a aplicação corre sem Internet.

set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
MIN_PYTHON_MINOR=11            # numpy 2.3 e scikit-learn 1.9 pedem Python ≥ 3.11
MIN_FREE_DISK_GB=10            # os três modelos ocupam ~9 GB
NEWEST_GCC_FOR_CUDA=13         # o CUDA 12 não aceita gcc mais recente como compilador do anfitrião
APP_PORT=8501
APP_URL="http://localhost:${APP_PORT}"
APP_READY_TIMEOUT_SECONDS=120
LOG_DIR=".run_logs"
TOTAL_STEPS=5

# --- Apresentação -----------------------------------------------------------------------------------------------------
if [[ -t 1 ]]; then
    BOLD=$'\e[1m'; DIM=$'\e[2m'; GREEN=$'\e[32m'; YELLOW=$'\e[33m'; RED=$'\e[31m'; BLUE=$'\e[34m'; RESET=$'\e[0m'
else
    BOLD=""; DIM=""; GREEN=""; YELLOW=""; RED=""; BLUE=""; RESET=""
fi
SCRIPT_START=$SECONDS
step_number=0

step()  { step_number=$((step_number + 1)); printf '\n%s[%d/%d] %s%s\n' "$BOLD$BLUE" "$step_number" "$TOTAL_STEPS" "$1" "$RESET"; }
ok()    { printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$1"; }
info()  { printf '  %s·%s %s\n' "$DIM" "$RESET" "$1"; }
warn()  { printf '  %s!%s %s\n' "$YELLOW" "$RESET" "$1"; }
fail()  { printf '\n  %s✗ %s%s\n' "$RED" "$1" "$RESET" >&2; exit 1; }

# Corre um comando demorado e silencioso com um contador de tempo; se falhar, mostra o fim do registo.
run_quietly() {
    local message=$1 log_file="$LOG_DIR/$2"; shift 2
    local started=$SECONDS
    "$@" >"$log_file" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        [[ -t 1 ]] && printf '\r  %s… %s (%ds)%s' "$DIM" "$message" $((SECONDS - started)) "$RESET"
        sleep 1
    done
    [[ -t 1 ]] && printf '\r\e[K'
    if ! wait "$pid"; then
        tail -n 25 "$log_file" | sed 's/^/    /' >&2
        fail "$message falhou. Registo completo: $log_file"
    fi
    ok "$message ($((SECONDS - started)) s)"
}

python_run() { "$PYTHON" "$@"; }

# Num venv ou conda o pip instala lá; no Python do sistema instala para o utilizador.
pip_install() {
    local flags=()
    if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
        flags=(--user --break-system-packages)
    fi
    python_run -m pip install --disable-pip-version-check "${flags[@]}" "$@"
}

mkdir -p "$LOG_DIR"
printf '%s🔎 ScamSherlock%s: deteção de burlas por SMS com um LLM local e RAG.\n' "$BOLD" "$RESET"

# --- 1. Requisitos --------------------------------------------------------------------------------------------------
step "Verificar requisitos"
command -v "$PYTHON" >/dev/null || fail "Não encontrei '$PYTHON'. Instala o Python 3.$MIN_PYTHON_MINOR ou mais recente."
python_minor=$(python_run -c 'import sys; print(sys.version_info.minor if sys.version_info.major == 3 else 0)')
(( python_minor >= MIN_PYTHON_MINOR )) || fail "É preciso Python ≥ 3.$MIN_PYTHON_MINOR (tens $(python_run -V))."
ok "$(python_run -V)"
python_run -m pip --version >/dev/null 2>&1 || fail "Falta o pip: sudo apt install python3-pip"

free_disk_gb=$(df -Pk . | awk 'NR == 2 { print int($4 / 1024 / 1024) }')
if (( free_disk_gb < MIN_FREE_DISK_GB )); then
    warn "Só há ${free_disk_gb} GB livres; os modelos precisam de ~${MIN_FREE_DISK_GB} GB."
else
    ok "${free_disk_gb} GB livres em disco"
fi

use_cuda=false
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
    if command -v nvcc >/dev/null; then
        use_cuda=true
        ok "GPU: $gpu_name (CUDA)"
    else
        warn "GPU $gpu_name sem CUDA toolkit: o LLM corre no CPU (mais lento). Para a GPU: sudo apt install nvidia-cuda-toolkit"
    fi
else
    info "Sem GPU NVIDIA: o LLM corre no CPU (cada análise demora mais)."
fi

# --- 2. Dependências -------------------------------------------------------------------------------------------------
step "Instalar dependências Python"
llama_version=$(sed -n 's/^llama-cpp-python==\([^ ]*\).*/\1/p' requirements.txt)
llama_status=$(python_run - "$llama_version" <<'EOF' 2>/dev/null || echo missing
import sys
import llama_cpp
if llama_cpp.__version__ != sys.argv[1]:
    print("missing")
else:
    print("gpu" if llama_cpp.llama_supports_gpu_offload() else "cpu")
EOF
)

if [[ $llama_status == gpu || ( $llama_status == cpu && $use_cuda == false ) ]]; then
    ok "llama-cpp-python $llama_version já instalado ($llama_status)"
else
    if [[ $use_cuda == true ]]; then
        cuda_arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
        cmake_args="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=$cuda_arch"
        gcc_major=$(gcc -dumpversion 2>/dev/null | cut -d. -f1)
        if (( ${gcc_major:-0} > NEWEST_GCC_FOR_CUDA )) && command -v "g++-$NEWEST_GCC_FOR_CUDA" >/dev/null; then
            host_compiler=$(command -v "g++-$NEWEST_GCC_FOR_CUDA")
            export CUDAHOSTCXX=$host_compiler
            cmake_args+=" -DCMAKE_CUDA_HOST_COMPILER=$host_compiler"
        fi
        export CMAKE_ARGS=$cmake_args
        info "A compilar com CUDA (arquitetura $cuda_arch): demora 5 a 15 minutos, só desta vez."
    else
        info "A compilar para CPU: demora alguns minutos, só desta vez."
    fi
    run_quietly "Compilar llama-cpp-python $llama_version" llama_cpp_build.log \
        pip_install --force-reinstall --no-deps --no-cache-dir "llama-cpp-python==$llama_version"
fi
run_quietly "Restantes pacotes (requirements.txt)" pip_install.log pip_install -r requirements.txt

# --- 3. Modelos ------------------------------------------------------------------------------------------------------
step "Descarregar os modelos (só os que faltam)"
# Os nomes vêm do config.py: o LLM da análise e o atacante e o defensor da arena.
read -r -a model_names < <(python_run -c \
    'import config; print(config.LLM_NAME, config.ARENA_ATTACKER_LLM_NAME, config.ARENA_DEFENDER_LLM_NAME)')
(( ${#model_names[@]} > 0 )) || fail "Não consegui ler os nomes dos modelos do config.py."
python_run -m scripts.setup.download_models "${model_names[@]}" 2>&1 | sed 's/^/  /' \
    || fail "O download falhou. Confirma a ligação à Internet e volta a correr ./run.sh"

# --- 4. Testes -------------------------------------------------------------------------------------------------------
step "Testar"
run_quietly "Testes (pytest)" pytest.log python_run -m pytest -q
info "$(tail -n 1 "$LOG_DIR/pytest.log")"

# --- 5. Interface ----------------------------------------------------------------------------------------------------
step "Abrir a interface"
info "Preparado em $((SECONDS - SCRIPT_START)) s. A interface abre em $APP_URL (Ctrl+C para sair)."
info "A 1.ª análise demora mais: o LLM está a ser carregado para a memória."

# Abre o browser quando o servidor responder (sem o --server.headless o Streamlit pede um email na 1.ª vez).
(
    for _ in $(seq "$APP_READY_TIMEOUT_SECONDS"); do
        if curl -fs "$APP_URL/_stcore/health" >/dev/null 2>&1; then
            ok "Pronto: $APP_URL"
            for opener in xdg-open open; do
                command -v "$opener" >/dev/null && { "$opener" "$APP_URL" >/dev/null 2>&1 & break; }
            done
            exit 0
        fi
        sleep 1
    done
) &

exec "$PYTHON" -m streamlit run app.py --server.headless true --server.port "$APP_PORT"
