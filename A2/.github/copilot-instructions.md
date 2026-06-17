# Project Guidelines

## Code Style
- Keep implementation code in `coding/` and keep notebook explanations concise and reproducible.
- Reuse `CorpusReader` and `normalize_en_line` from `coding/utils.py` instead of re-implementing preprocessing logic.
- Follow existing naming used in the notebook for core hyperparameters: `window_size`, `k`, `emb_size`, `min_count`.
- Keep markdown math in standard LaTeX form (inline `$...$`, block `$$...$$`) as in `written/A2_written.md`.

## Architecture
- Primary workflow lives in `coding/A2_w2v.ipynb`.
- Data preprocessing and negative sampling utilities live in `coding/utils.py`.
- Training corpus and evaluation set are file-based inputs under `coding/`:
  - `coding/shakespeare.txt`
  - `coding/questions-words-shakespeare.csv`
- Result interpretation is documented in:
  - `coding/report/A2_report_2.md`
  - `written/A2_written.md`

## Build and Test
- Install minimal dependencies before running the notebook:
  - `pip install torch numpy matplotlib pandas scikit-learn gensim`
- Run from `coding/` so notebook-relative paths resolve correctly:
  - `cd coding && jupyter notebook A2_w2v.ipynb`
- Quick smoke check for preprocessing module:
  - `cd coding && python -c "from utils import CorpusReader; c=CorpusReader('shakespeare.txt', min_count=1, lang='en'); print(c.vocab_size)"`

## Conventions
- This assignment intentionally uses notebook-first experimentation. Prefer minimal, targeted edits over broad refactors.
- Preserve relative-path assumptions in the notebook (for example `shakespeare.txt` and `questions-words-shakespeare.csv` are expected in current working directory).
- Keep output artifacts and report images under `coding/report/`.
- Link to existing documents instead of duplicating narrative content:
  - Experiment summary: `coding/report/A2_report_2.md`
  - Written derivations: `written/A2_written.md`

## Common Pitfalls
- Running from workspace root can break file loading in notebook cells that assume `coding/` as current directory.
- `CorpusReader` defaults to `lang='zh'`; use `lang='en'` for Shakespeare data.
- The notebook includes optional GPU/MPS selection; always keep CPU fallback paths working.