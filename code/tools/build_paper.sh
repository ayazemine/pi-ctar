#!/usr/bin/env bash
# Rebuild every paper asset, every number macro and the PDFs from the result files.
#   bash tools/build_paper.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-gpu/Scripts/python
export PYTHONIOENCODING=utf-8
rm -rf paper_assets
$PY analyze_and_export.py --runs-dir runs/full --out-dir paper_assets
$PY analyze_and_export.py --runs-dir runs_sens_netattr/full --out-dir paper_assets/sens_network_attributional \
    --proposed PICTAR --config configs/sens_network_attributional.yaml
$PY tools/organize_paper_assets.py
$PY tools/paper_numbers.py
cd paper_text
pdflatex -interaction=nonstopmode fig_methodology.tex > /dev/null
for doc in main supplementary; do
  [ -f "$doc.tex" ] || continue
  pdflatex -interaction=nonstopmode "$doc.tex" > /dev/null || true
  if grep -q "\\\\bibliography" "$doc.tex"; then
    bibtex "$doc" > /dev/null || true
  fi
  pdflatex -interaction=nonstopmode "$doc.tex" > /dev/null || true
  pdflatex -interaction=nonstopmode "$doc.tex" > /dev/null || true
  grep -E "^!|undefined" "$doc.log" | sort | uniq -c || true
  grep -o "Output written on $doc.pdf ([0-9]* pages" "$doc.log" || true
done
