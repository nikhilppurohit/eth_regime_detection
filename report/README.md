# Report

`report.tex` is a concise (~6–8 page) research note covering the mathematics, methodology and
findings of this project. It is self-contained: all figures live in `figures/`.

## Build

**Overleaf (no install):** create a new project, upload `report.tex` and the `figures/` folder
(keep the folder structure), and compile. This is the recommended path.

**Local TeX install:**

```bash
cd report
pdflatex report.tex   # run twice so references/labels resolve
```

## Figures

`figures/` is populated automatically by the main runner:

```bash
python ../main.py     # runs the full pipeline, then copies the curated PNGs into figures/
```

If you only need the figures refreshed, re-run `main.py` (it copies them as its last step).
All numbers in the report are produced by the repository scripts in `../` — nothing is
hand-entered.
