#!/usr/bin/env bash
# Build the paper: Markdown -> HTML (always) and -> PDF (if a LaTeX engine or wkhtmltopdf exists).
set -euo pipefail
cd "$(dirname "$0")"
pandoc BioQKD.md --citeproc --bibliography=references.bib --csl=ieee.csl \
  -s --mathjax -o BioQKD.html --metadata title="BioQKD" 2>/dev/null || \
pandoc BioQKD.md --citeproc --bibliography=references.bib -s --mathjax --css style.css --self-contained -o BioQKD.html 2>/dev/null || pandoc BioQKD.md --citeproc --bibliography=references.bib -s --mathjax --css style.css -o BioQKD.html
if command -v tectonic >/dev/null; then
  pandoc BioQKD.md --citeproc --bibliography=references.bib --pdf-engine=tectonic -o BioQKD.pdf
elif command -v xelatex >/dev/null; then
  pandoc BioQKD.md --citeproc --bibliography=references.bib --pdf-engine=xelatex -o BioQKD.pdf
elif command -v wkhtmltopdf >/dev/null; then
  wkhtmltopdf BioQKD.html BioQKD.pdf
else
  echo "no PDF engine found; BioQKD.html built"
fi
# macOS fallback: headless Chrome
if [ ! -f BioQKD.pdf ] && [ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]; then
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
    --virtual-time-budget=15000 --print-to-pdf="$PWD/BioQKD.pdf" "file://$PWD/BioQKD.html" 2>/dev/null && echo "BioQKD.pdf built with Chrome"
fi
