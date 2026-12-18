# Data

Nothing in this folder is tracked. The code reads these files from here (`data_dir` is `data` in every config):

| File | What it is | How it is made |
|---|---|---|
| `corpus.json` | 20 Newsgroups, cleaned, train and test split | `experiments/data/corpus.py` |
| `lda_octis.joblib`, `octis_words.json`, `octis/` | the LDA teacher (20 topics) and its vocabulary | `python -m experiments.data.teacher --config configs/paper/teacher.json` |
| `translations.json` | 1,000 test posts (first 150 words) in English, German, French, Spanish and Chinese | `experiments/data/translations.py`, Marian `Helsinki-NLP/opus-mt-en-{de,fr,es,zh}` |

A re-translation will not match the released files byte for byte (Marian versions and GPU kernels differ), so scores
can move by a few documents. To reproduce the reported numbers exactly, use the released files.
