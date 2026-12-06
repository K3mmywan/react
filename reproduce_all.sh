#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    cat <<'HELP'
Usage: ./reproduce_all.sh [--dry-run]

Reproduce TABLE IV and TABLE VI using the bundled environment and checkpoints.
The full run writes 21 TABLE IV rows and 9 TABLE VI dataset/variant rows.
Set ARTIFACT_DATA_ROOT to reuse a shared dataset directory, or set a separate
ARTIFACT_DATA_<DATASET_ID> variable for each dataset. Missing datasets are downloaded.
Results and logs are written to a new directory under runs/.
HELP
}

dry_run=false
case "${1:-}" in
    "") ;;
    --dry-run) dry_run=true ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
for dataset in tanksandtemples deepblending mipnerf360; do
    variable="ARTIFACT_DATA_${dataset^^}"
    if [[ -n "${ARTIFACT_DATA_ROOT:-}" && -z "${!variable:-}" ]]; then
        export "$variable=$ARTIFACT_DATA_ROOT"
    fi
done

if "$dry_run"; then
    python table_iv.py --dry-run
    python table_vi.py --dry-run
    exit 0
fi

if ! command -v conda >/dev/null; then
    echo 'Conda is missing from PATH. Run this script in the prepared artifact image.' >&2
    exit 1
fi

codec_paths="${REACT_CODEC_ROOT:-$PWD/third_party/REACT}/codec_paths.env"
if [[ -r "$codec_paths" ]]; then
    source "$codec_paths"
fi
appdec="${REACT_APPDEC_MULTIFILE:-${REACT_CODEC_ROOT:-$PWD/third_party/REACT}/video_codec_build/AppDecode/AppDecMultiFiles/AppDecMultiFiles}"
if [[ ! -x "$appdec" ]]; then
    echo "REACT multifile decoder unavailable at $appdec" >&2
    exit 1
fi

mkdir -p runs
output=$(mktemp -d "$PWD/runs/reproduce_all.XXXXXX")
chmod a+rx "$output"
echo "Results directory: $output"

prepare() {
    python tools/validate_artifact.py
    conda run --no-capture-output -n "${ARTIFACT_ENV_OURS:-react}" python -c \
        'import ctypes, torch, bc1_speedy_native_loader; ctypes.CDLL("libnvcuvid.so.1"); raise SystemExit(0 if torch.cuda.is_available() else "CUDA GPU unavailable")'
    conda run --no-capture-output -n "${ARTIFACT_ENV_FCGS:-fcgs}" python -c \
        'import shutil; raise SystemExit(0 if shutil.which("tmc3") else "FCGS requires tmc3 on PATH")'
    python environment/fetch_metric_weights.py
    local dataset
    for dataset in tanksandtemples deepblending mipnerf360; do
        if ! python artifact.py dataset --dataset "$dataset" --verify-only; then
            python artifact.py dataset --dataset "$dataset" || return
        fi
    done
}

prepare 2>&1 | tee "$output/setup.log"
python -u table_iv.py --output "$output/table_iv.csv" 2>&1 | tee "$output/table_iv.log"
python -u table_vi.py --output "$output/table_vi.csv" 2>&1 | tee "$output/table_vi.log"
printf 'TABLE IV: %s\nTABLE VI: %s\n' "$output/table_iv.csv" "$output/table_vi.csv"
