#!/usr/bin/env bash
# Rebuild the README teaser from its TikZ source.
#
#   ./img/teaser/build_teaser.sh          # writes fig_teaser.pdf and fig_teaser.svg
#   ./img/teaser/build_teaser.sh --png    # also writes fig_teaser.png (300 dpi)
#
# Needs pdflatex (TeX Live or MacTeX with tikz, lmodern, pifont) and pdftocairo (poppler).
# Edit fig_teaser.tex to change the figure; the numbers it shows are listed in its header.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PNG=false
[ "${1:-}" = "--png" ] && PNG=true

for tool in pdflatex pdftocairo; do
  command -v "$tool" >/dev/null || { echo "error: $tool not found" >&2; exit 1; }
done

BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

cd "$HERE"
if ! pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$BUILD" teaser.tex >/dev/null; then
  grep -A5 '^!' "$BUILD/teaser.log" >&2 || tail -20 "$BUILD/teaser.log" >&2
  exit 1
fi

cp "$BUILD/teaser.pdf" fig_teaser.pdf
pdftocairo -svg fig_teaser.pdf fig_teaser.svg
echo "wrote $HERE/fig_teaser.pdf"
echo "wrote $HERE/fig_teaser.svg"

if $PNG; then
  pdftocairo -png -r 300 -singlefile fig_teaser.pdf fig_teaser
  echo "wrote $HERE/fig_teaser.png"
fi
