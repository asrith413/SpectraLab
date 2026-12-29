# Paper draft

This is an unsubmitted draft in the IEEE Access format. Nothing in it has been peer reviewed. The publication date and DOI at the top are template placeholders.

- [SpectraLab_Paper.pdf](SpectraLab_Paper.pdf) is the compiled draft.
- `SpectraLab_Paper.tex` is the source, and `fig1` to `fig3` are its figures.

The IEEE class file, logos and fonts are not included because they belong to IEEE and the font vendors. To compile the source, download the IEEE Access LaTeX template from IEEE and put these files in the same folder.

To redraw the figures, run this from the repository root:

```sh
uv run --with matplotlib python paper/make_figures.py docs/benchmarks/v9/flagged-windows.npz
```

Still to fill in: authors and affiliation, corresponding author, funding, repository link, acknowledgment with the AI-use disclosure that IEEE requires, and biographies.
