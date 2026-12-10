# Data

Nothing in this folder is tracked. The code reads these files from here (`data_dir` is `data` in every Experiment 1 config and `data/amazon` in every Experiment 2 config):

| File | What it is | How it is made |
|---|---|---|
| `corpus.json` | 20 Newsgroups, cleaned, train and test split | `experiments/data/corpus.py` |
| `lda_octis.joblib`, `octis_words.json`, `octis/` | the LDA teacher (20 topics) and its vocabulary | `python -m experiments.data.teacher --config configs/paper/teacher.json` |
| `translations.json` | 1,000 test posts (first 150 words) in English, German, French, Spanish and Chinese | `experiments/data/translations.py`, Marian `Helsinki-NLP/opus-mt-en-{de,fr,es,zh}` |
| `train_de.json` | the training posts, whole, machine-translated into German (used by the extension) | `translate(texts=..., lang="de")` in `experiments/data/translations.py`, as for the test set |
| `amazon/train.json`, `val.json`, `test.json` | Experiment 2: Amazon Reviews 2023, 11 categories (genres) by 3 sentiment levels (low 1 to 2 stars, medium 3, high 5); 500 training, 150 validation and 150 test reviews per cell | `experiments/composition/download_reviews.py`, then `experiments/composition/build_data.py`, which keeps a review only if both judges give its true label a probability of at least 0.9 |
| `amazon/judges.joblib` | the two TF-IDF classifiers (genre and sentiment), trained on a separate pool of reviews | `experiments/composition/build_data.py`; they filter the reviews and score the generated ones |

The extension also reads `extensions/two_latents/data/train_{fr,es,zh}.json`, made by
`extensions/two_latents/translate_train.py`.

A re-translation will not match the released files byte for byte (Marian versions and GPU kernels differ), so scores
can move by a few documents. To reproduce the reported numbers exactly, use the released files.
