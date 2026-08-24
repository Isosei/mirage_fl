#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:---analysis-only}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

compile_paper() {
  cd "$ROOT/paper"
  pdflatex -interaction=nonstopmode -halt-on-error mirage_fl.tex >/dev/null
  biber mirage_fl >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error mirage_fl.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error mirage_fl.tex >/dev/null
}

if [[ "$MODE" == "--full" ]]; then
  echo "[1/7] Verifying retained source data"
  (cd "$ROOT/data/raw" && sha256sum -c SHA256SUMS.txt)
  echo "[2/7] Rebuilding processed real-record tables"
  python "$ROOT/src/prepare_data.py"
  echo "[3/7] Re-running 20-client experiments"
  rm -f "$ROOT/results/raw/"{headline,ablation,fraction,cross}_*.csv \
        "$ROOT/results/raw/"{headline,ablation,fraction,cross}_*_errors.json
  for dom in UNSW-NB15 NF-BoT-IoT NF-ToN-IoT Mirai-Flow; do
    python "$ROOT/src/run_batch.py" headline "$dom"
    python "$ROOT/src/run_batch.py" ablation "$dom"
    python "$ROOT/src/run_batch.py" fraction "$dom"
    python "$ROOT/src/run_batch.py" cross "$dom"
  done
  echo "[4/7] Running packet-format validator"
  python "$ROOT/src/validate_packet_timing.py"
  echo "[5/7] Running CPU timing benchmark"
  python "$ROOT/src/run_runtime.py"
else
  echo "Analysis-only mode: retained completed experiment files are not overwritten."
  echo "Use ./run_all.sh --full to execute the full experiment matrix again."
fi

echo "[6/7] Regenerating statistical tables and PDF figures"
python "$ROOT/src/analyze_results.py"
python "$ROOT/src/make_paper_tables.py"

echo "[7/7] Compiling the two-column manuscript and running checks"
compile_paper
python "$ROOT/verify_package.py"
echo "Complete: $ROOT/paper/mirage_fl.pdf"
