BioQKD arXiv submission package
================================
Contents:
  BioQKD.tex       main source (self-contained; bibliography embedded by citeproc)
  preamble.tex     \usepackage lines (geometry, graphicx, booktabs, amsmath, hyperref, xeCJK, float, caption)
  figures/         fig1_keyrate_distance.png, fig2_radical_pair.png,
                   fig3_immune_sweep.png, fig4_timeline.png, fig6_dna_vault.png
  arxiv_README.txt this file

Build locally with Tectonic (single binary, downloads TeX packages on demand):
  tectonic -X compile BioQKD.tex

Or any XeLaTeX-capable TeX Live 2021+ distribution:
  xelatex BioQKD.tex ; xelatex BioQKD.tex

arXiv notes:
  - Engine: XeLaTeX (needed for the 中文摘要 via xeCJK + Songti SC)
  - If arXiv's XeLaTeX run cannot find Songti SC, change \setCJKmainfont to any
    installed CJK font (Noto Sans CJK SC, FandolSong-Regular, etc.) in preamble.tex
  - No separate .bbl / .bib needed — the bibliography is embedded in BioQKD.tex
    (pandoc --citeproc produced a self-contained \begin{thebibliography} block).

Suggested arXiv metadata:
  Title    : BioQKD: Biologically Inspired Quantum Key Distribution —
             Radical-Pair Entropy, Immune Monitoring and DNA Key Vaults
             for Decoy-State BB84
  Authors  : Lurong Pan (潘麓蓉)
  Primary  : quant-ph
  Cross    : cs.CR, q-bio.BM
  License  : CC BY 4.0
  Code     : https://github.com/lurongpan47/bioqkd  (MIT)
