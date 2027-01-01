#!/usr/bin/env bash
# Reproducible runner for capturing lossless PDkit v1.5.0 golden baselines.
#
# Supports:
#   --mode docker      : Isolated Python 3.11 + GSL container on untouched git tag 1.5.0 (recommended)
#   --mode venv        : Local Python 3.11 virtualenv + detached git worktree at tag 1.5.0
#   --mode current-env : Run against currently active Python/PDkit (for governed ADR bumps)
#
# Examples:
#   ./tests/parity/v150_runner/run_v150_baseline.sh --track public
#   PDKIT_DATA_DIR=../data ./tests/parity/v150_runner/run_v150_baseline.sh --track private
#   ./tests/parity/v150_runner/run_v150_baseline.sh --mode current-env --track public \
#       --baseline-version v1.5.0+adr0001 --bump-adr docs/adr/ADR-0001-example.md --only reaction
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

TRACK="public"
MODE="auto"
BASELINE_VERSION="v1.5.0"
TAG_REF="1.5.0"
DATA_DIR="${PDKIT_DATA_DIR:-}"
OUT_DIR=""
BUMP_ADR=""
ONLY_SECTIONS=""
SKIP_VOICE="0"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --track) TRACK="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --baseline-version) BASELINE_VERSION="$2"; shift 2 ;;
        --tag) TAG_REF="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --bump-adr) BUMP_ADR="$2"; shift 2 ;;
        --only) ONLY_SECTIONS="$2"; shift 2 ;;
        --skip-voice) SKIP_VOICE="1"; shift 1 ;;
        --python) PYTHON_BIN="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${OUT_DIR}" ]]; then
    if [[ "${TRACK}" == "private" ]]; then
        OUT_DIR="${REPO_ROOT}/tests/parity/golden_private/${BASELINE_VERSION}"
    else
        OUT_DIR="${REPO_ROOT}/tests/parity/golden/${BASELINE_VERSION}"
    fi
fi

if [[ "${TRACK}" == "private" && -z "${DATA_DIR}" ]]; then
    echo "ERROR: --track private requires --data-dir or PDKIT_DATA_DIR." >&2
    exit 2
fi

if [[ "${MODE}" == "auto" ]]; then
    if [[ -n "${BUMP_ADR}" ]]; then
        MODE="current-env"
    elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        MODE="docker"
    elif command -v python3.11 >/dev/null 2>&1; then
        MODE="venv"
    else
        echo "ERROR: Neither Docker nor python3.11 was found for untouched tag ${TAG_REF}." >&2
        echo "Install Docker or python3.11, or pass --mode current-env explicitly." >&2
        exit 2
    fi
fi

EXTRA_ARGS=(
    --track "${TRACK}"
    --baseline-version "${BASELINE_VERSION}"
)
if [[ -n "${BUMP_ADR}" ]]; then
    EXTRA_ARGS+=(--bump-adr "${BUMP_ADR}")
fi
if [[ -n "${ONLY_SECTIONS}" ]]; then
    EXTRA_ARGS+=(--only "${ONLY_SECTIONS}")
fi
if [[ "${SKIP_VOICE}" == "1" ]]; then
    EXTRA_ARGS+=(--skip-voice)
fi

mkdir -p "${OUT_DIR}"

if [[ "${MODE}" == "current-env" ]]; then
    if [[ -n "${DATA_DIR}" ]]; then
        EXTRA_ARGS+=(--data-dir "${DATA_DIR}")
    fi
    EXTRA_ARGS+=(--output-dir "${OUT_DIR}")
    echo "[v150_runner] Running in current-env mode (${PYTHON_BIN}) -> ${OUT_DIR}"
    (cd "${REPO_ROOT}" && "${PYTHON_BIN}" -m tests.parity.generate_golden "${EXTRA_ARGS[@]}")
    exit 0
fi

if [[ "${MODE}" == "docker" ]]; then
    IMAGE_TAG="pdkit-v150-baseline:py311"
    echo "[v150_runner] Building Docker image ${IMAGE_TAG}..."
    docker build -f "${SCRIPT_DIR}/Dockerfile.v150" -t "${IMAGE_TAG}" "${REPO_ROOT}"

    DOCKER_VOLUMES=(
        -v "${REPO_ROOT}:/repo:ro"
        -v "${OUT_DIR}:/output"
    )
    if [[ -n "${DATA_DIR}" ]]; then
        ABS_DATA_DIR="$(cd "${DATA_DIR}" && pwd)"
        DOCKER_VOLUMES+=(-v "${ABS_DATA_DIR}:/input_data:ro")
        EXTRA_ARGS+=(--data-dir /input_data)
    fi
    EXTRA_ARGS+=(--output-dir /output)

    echo "[v150_runner] Capturing untouched tag ${TAG_REF} inside container -> ${OUT_DIR}"
    docker run --rm \
        -e OPENBLAS_CORETYPE=Haswell \
        "${DOCKER_VOLUMES[@]}" \
        --entrypoint /bin/bash \
        "${IMAGE_TAG}" -lc "
            set -euo pipefail
            git clone --quiet /repo /tmp/pdkit_v150
            cd /tmp/pdkit_v150
            git checkout --quiet '${TAG_REF}'
            pip install --no-deps --no-build-isolation -e .
            # Keep untouched v1.5.0 source; run modern capture harness from /repo/tests
            PYTHONPATH='/tmp/pdkit_v150:/tmp/pdkit_v150/pdkit:/repo' \
                python -m tests.parity.generate_golden ${EXTRA_ARGS[*]@Q}
        "
    exit 0
fi

if [[ "${MODE}" == "venv" ]]; then
    WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/pdkit_v150_work.XXXXXX")"
    trap 'git -C "${REPO_ROOT}" worktree remove --force "${WORK_TMP}/src" >/dev/null 2>&1 || true; rm -rf "${WORK_TMP}"' EXIT

    echo "[v150_runner] Creating detached worktree at tag ${TAG_REF}..."
    git -C "${REPO_ROOT}" worktree add --detach "${WORK_TMP}/src" "${TAG_REF}"

    python3.11 -m venv "${WORK_TMP}/venv"
    # shellcheck disable=SC1091
    source "${WORK_TMP}/venv/bin/activate"
    export OPENBLAS_CORETYPE=Haswell

    pip install --upgrade "pip<25" "setuptools<81" wheel
    pip install \
        "numpy==1.23.5" "scipy==1.12.0" "pandas==1.5.3" \
        "scikit-learn==1.3.2" "tsfresh==0.21.0" "PyWavelets==1.4.1" \
        "pandas-validator==0.5.0" "pyarrow==15.0.2" \
        "soundfile==0.12.1" "praat-parselmouth==0.4.6" \
        "librosa==0.10.2.post1" "EMD-signal==1.6.4" "tqdm==4.66.5" "matplotlib==3.8.4"
    pip install --no-deps --no-build-isolation -e "${WORK_TMP}/src"

    if [[ -n "${DATA_DIR}" ]]; then
        EXTRA_ARGS+=(--data-dir "${DATA_DIR}")
    fi
    EXTRA_ARGS+=(--output-dir "${OUT_DIR}")

    echo "[v150_runner] Capturing untouched tag ${TAG_REF} via Python 3.11 venv -> ${OUT_DIR}"
    PYTHONPATH="${WORK_TMP}/src:${WORK_TMP}/src/pdkit:${REPO_ROOT}" \
        python -m tests.parity.generate_golden "${EXTRA_ARGS[@]}"
    exit 0
fi

echo "ERROR: Unsupported --mode '${MODE}'" >&2
exit 2
