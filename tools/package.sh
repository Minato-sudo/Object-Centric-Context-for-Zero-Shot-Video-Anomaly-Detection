#!/usr/bin/env bash
# Builds the submission zips next to the project folder (../):
#   ./tools/package.sh code       -> ../G22_AnyAnomaly_code.zip     (code, results, report, slides; no frames)
#   ./tools/package.sh dataset    -> ../G22_AnyAnomaly_dataset.zip  (Ped2 stress-test split, labels, splits, docs)
#   ./tools/package.sh            -> both
# Big run logs are copied with progress bars and repeated warnings removed; the originals are not touched.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJ=$(pwd)
OUT=$(dirname "$PROJ")
DATA=${DATA_ROOT:-$HOME/datasets}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

code() {
  local d="$TMP/G22_AnyAnomaly_code"
  mkdir -p "$d"
  rsync -a --exclude '__pycache__' --exclude '*.pt' --exclude 'videos/' --exclude '.git' --exclude 'node_modules' \
    --exclude 'demo/cache' --exclude 'third_party/Paper-AnyAnomaly/results' --exclude 'results/cache' \
    --exclude 'demo_server.log' --exclude '.pytest_cache' \
    README.md RUN_GUIDE.md DATASET.md requirements.txt configs core demo tools tests data third_party \
    ground_truth_extra results report docs legacy "$d/"
  find "$d/results" -name "*.log" -size +1M | while read -r f; do
    { echo "[log trimmed for submission: progress bars and repeated warnings removed]"
      tr '\r' '\n' < "$f" | grep -v -E "MatMul8bitLt: inputs will be cast|FutureWarning|warnings.warn|^ *\|?[█ -]*\| [0-9.]+%|^ *[0-9]+ video:|Loading weights|^\s*$" || true
    } > "$f.t"
    mv "$f.t" "$f"
  done
  rm -f "$OUT/G22_AnyAnomaly_code.zip"
  (cd "$TMP" && zip -qr "$OUT/G22_AnyAnomaly_code.zip" G22_AnyAnomaly_code)
  echo "wrote $OUT/G22_AnyAnomaly_code.zip ($(du -h "$OUT/G22_AnyAnomaly_code.zip" | cut -f1))"
}

dataset() {
  local d="$TMP/G22_AnyAnomaly_dataset"
  mkdir -p "$d/frames" "$d/labels" "$d/scripts"
  for c in lowlight noise lowres; do
    [ -d "$DATA/ped2_$c" ] || { echo "missing $DATA/ped2_$c: run python -m tools.make_stress first"; exit 1; }
    cp -r "$DATA/ped2_$c" "$d/frames/"
  done
  cp -r ground_truth_extra/* "$d/labels/"
  cp data/splits.json DATASET.md "$d/"
  cp tools/make_stress.py tools/prepare_ped2.py tools/prepare_shanghai.py "$d/scripts/"
  cat > "$d/README.txt" <<'EOF'
G22 AnyAnomaly project: dataset package

frames/ped2_{lowlight,noise,lowres}/testing/TestNNN/*.jpg
    Stress-test split (failure cases), derived from the UCSD Ped2 test set by scripts/make_stress.py
    (deterministic, seed 0). 3 conditions x 12 videos x 2,010 frames.
labels/
    Frame-level labels in the AnyAnomaly format: c-<dataset>_labels/*.h5 (one 0/1 array per video)
    and the video lists c-<dataset>.json / c-<dataset>-multiple.json, for ped2 and the three stress sets.
    Copy into the code repository's ground_truth_extra/.
splits.json
    The standard, failure-case and stress evaluation sets used in the report.
DATASET.md
    Sources, sizes, preprocessing, the challenging subsets, ethics and licensing.

Raw benchmark frames are not redistributed; download them from their sources:
    UCSD Ped2: http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz  (then scripts/prepare_ped2.py)
    ShanghaiTech (C-ShT): Kaggle nikanvasei/shanghaitech-campus-dataset-test and nikanvasei/shanghaitech-campus-dataset
                          (then scripts/prepare_shanghai.py)
    C-Avenue: avenue.zip linked in https://github.com/SkiddieAhn/Paper-AnyAnomaly
    C-ShT / C-Avenue labels: in the authors' repository (ground_truth/), included in our code zip under third_party/.
Place frames under ~/datasets/ (e.g. ~/datasets/ped2_lowlight/testing/Test001/000.jpg).
EOF
  rm -f "$OUT/G22_AnyAnomaly_dataset.zip"
  (cd "$TMP" && zip -qr "$OUT/G22_AnyAnomaly_dataset.zip" G22_AnyAnomaly_dataset)
  echo "wrote $OUT/G22_AnyAnomaly_dataset.zip ($(du -h "$OUT/G22_AnyAnomaly_dataset.zip" | cut -f1))"
}

case "${1:-both}" in
  code) code ;;
  dataset) dataset ;;
  both) code; dataset ;;
  *) echo "usage: $0 [code|dataset|both]"; exit 1 ;;
esac
