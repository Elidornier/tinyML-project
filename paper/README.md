# Report

NeurIPS 2026 template (`neurips_2026.sty`, `preprint` option). Text marked with `\pending{...}` prints in red:
results that change once the uncapped reruns of initial state 2 finish, and items still to fill in.

```bash
# from the repo root: figures and every number in the text (writes paper/figures/ and paper/generated/stats.md)
python paper/make_figures.py                     # uncapped run on inits 0,1,3
python paper/make_figures.py --nocap-inits 0-3   # once init 2's uncapped reruns are pushed

# build the PDF (any one of these, from paper/)
latexmk -pdf main.tex
tectonic main.tex
# or upload the paper/ folder to Overleaf
```

When init 2 is in: rerun the script with `--nocap-inits 0-3`, copy the Run B numbers from `generated/stats.md`
into Tables 2-4 (setup, main results, efficiency) and the per-task table in Appendix B, update the Run B sentences in the abstract and Sections 4-7, and remove the
`\pending` markers.
