# LARVAE: Lightweight Aligned Residual Variational Autoencoders

This repository contains the code associated with the paper *LARVAE: Lightweight Aligned Residual Variational Autoencoders*.

> ***Abstract.*** The hidden states of large language models (LLMs) encode rich semantic and stylistic attributes, yet these factors are deeply entangled within a single activation space. We introduce a simple and effective framework for isolating and controlling interpretable attributes of documents such as topic and sentiment by adapting a frozen, pretrained LLM. Our approach builds a variational autoencoder (VAE) using lightweight LoRA adapters attached to a frozen Qwen2.5 backbone, which serves as an encoder and a prefix-conditioned decoder. To disentangle specific attributes, we align the latents to external reference distributions. However, instead of using the full adapted hidden state $h_{\text{on}}$, we align the residual $\Delta h = h_{\text{on}} - h_{\text{off}}$ of the adapted model relative to the frozen base model. As a case study, we show how the proposed LARVAE architecture separates topical information from language on English and machine-translated German, French, Spanish, and Chinese documents. Further, by training parallel genre and sentiment $\Delta h$ encoders jointly with a shared LoRA decoder under disjoint partial supervision on Amazon reviews, the architecture enables simultaneous, disentangled control over both the product category and sentiment of generated text, even in unseen combinations.

## Setup

We use [uv](https://docs.astral.sh/uv/) to manage the Python environment. From the repository root:

```bash
uv sync --frozen
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
```

`uv sync --frozen` installs the exact versions in `uv.lock` on Python 3.10, including the spaCy pipeline that the LDA preprocessing needs. Without uv, `pip install -e ".[test]"` in a Python 3.10 environment installs the same pinned versions from `pyproject.toml`.

All commands below run from the repository root, and all paths in the configs are relative to it. `data/` and `models/` are only read; everything new goes to `outputs/`.

`python -m pytest tests` runs the tests. Tests that need the model weights or the data skip themselves when those are missing.

## Data

The data and the trained weights are not in the repository. [`data/README.md`](data/README.md) lists every data file and how it is made, and [`models/README.md`](models/README.md) lists the trained models.

**Experiment 1** (20 Newsgroups, topic and language) can be rebuilt from public sources into a new folder, since `data/` is read-only:

```bash
python -m experiments.data.corpus --data-dir outputs/data --download-if-missing
python -m experiments.data.teacher --config configs/paper/teacher.json --data-dir outputs/data --output-dir outputs/data
```

The first command downloads 20 Newsgroups through scikit-learn, cleans it and writes `corpus.json`; without `--data-dir` it instead checks a rebuild against the released `data/corpus.json`. The second fits the LDA teacher, `lda_octis.joblib`, and needs the OCTIS 20NewsGroup vocabulary and corpus (`vocabulary.txt` and `corpus.tsv` from [`preprocessed_datasets/20NewsGroup`](https://github.com/MIND-Lab/OCTIS/tree/master/preprocessed_datasets/20NewsGroup)) in `outputs/data/octis/`. The machine-translated test set, `translations.json`, is made on a GPU by `experiments.data.translations.regenerate_translations`. Training and evaluation then take `--data-dir outputs/data`. A rebuilt teacher or translation does not match the released files byte for byte, so scores can move by a few documents; the released files reproduce the reported numbers.

**Experiment 2** (Amazon Reviews 2023, genre and sentiment) reads `data/amazon/`: `train.json`, `val.json` and `test.json`, lists of reviews with `text`, `genre` and `sentiment`, and `judges.joblib`, the two TF-IDF classifiers that filtered the reviews and that score the generated ones. It can be rebuilt the same way:

```bash
python -m experiments.composition.download_reviews --output-dir outputs/amazon/raw
python -m experiments.composition.build_data --raw-dir outputs/amazon/raw --output-dir outputs/amazon
```

The first command reads 40 evenly spaced slices of 15 MB from each of the 11 category files of [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), 6.6 GB in all, and keeps each review's rating, title, text, product id and time. The second cleans the reviews, trains the two judges on a separate pool of reviews, keeps the reviews to which both judges give the true label a probability of at least 0.9, and draws 500 training, 150 validation and 150 test reviews for each of the 33 cells; it takes a few minutes on a CPU. Training and evaluation then take `--data-dir outputs/amazon`.

## Configuration

Every command takes a JSON file through `--config PATH`. Command-line options override values in the file (`--seed 3`, `--output-dir outputs/x`, `--mu-from h`), and an unknown key is an error.

| Paper | Config key | Paper value |
|---|---|---|
| readout: adapter result $h_{\text{on}}$ or adapter residual $\Delta h$ | `mu_from` | `"h"` or `"delta"` |
| alignment weight $\lambda$ | `lam` | `1.0` |
| KL weight $\beta$ | `beta` | `0.5` |
| LoRA rank (alpha is twice the rank) | `lora_rank` | `16` |
| latent dimension $K$ | `num_topics` | `20` topics (Exp. 1), `11` genres (Exp. 2) |
| AdamW learning rates | `lr_encoder_lora`, `lr_decoder_lora`, `lr_linear_maps` | `5e-5`, `2e-4`, `1e-3` |
| epochs and batch size | `num_epochs`, `batch_size` | `4`, `16` |
| encoder and decoder tokens | `encoder_max_tokens`, `decoder_max_tokens` | `512`, `128` |
| Exp. 2: reviews with a genre target, $\mathbb{I}_g(x) = 1$ | `genre_target_on` | `"high"` (5 stars) |
| Exp. 2: reviews with a sentiment target, $\mathbb{I}_s(x) = 1$ | `sentiment_target_on` | `"Toys_and_Games"` |
| Exp. 2: each alignment term averaged over the reviews it applies to | `align_mean` | `"slice"` |

`mu_from` is the only difference between the two models of each experiment. The remaining keys:

- `base_model`, `teacher`, `min_words`: the language model, the LDA file in `data_dir`, and how many LDA words a training document needs (Exp. 1).
- `val_frac`: the share of training documents held out to pick the epoch (Exp. 1; Exp. 2 picks it on `val.json`).
- `seed`, `data_dir`, `output_dir`, `device`, `log_every`: where and how a run goes.
- `label_smoothing`, `sphere_tau`, `train_on` (Exp. 2): smoothed targets, latent means projected onto a sphere, and training only on the reviews with a target. Their defaults (`0`, `0`, `"all"`) are the paper's.
- `checkpoint_steps` saves the trained tensors at the listed steps.
- `max_train_texts`, `max_test_docs`, `max_steps` (training) and `max_docs`, `max_test_per_cell`, `texts_per_cell` (evaluation) shorten a run for testing. Left at their defaults they change nothing.

## Paper experiment configurations

**Experiment 1: topic without language.** Train the adapter-result and adapter-residual models on Qwen2.5-0.5B, and evaluate the pair:

```bash
python -m experiments.factorization.train --config configs/paper/factorization_h.json
python -m experiments.factorization.train --config configs/paper/factorization_delta.json
python -m experiments.factorization.evaluate --config configs/paper/evaluation.json --runs-dir outputs/factorization
```

Without `--runs-dir`, the evaluation scores the released pair in `models/final_0.5b`. The other seeds use the same configs with `--seed`, each pair in its own folder:

```bash
for seed in 1 2 3 4 5; do
  for model in h delta; do
    python -m experiments.factorization.train --config configs/paper/factorization_$model.json \
      --seed $seed --output-dir outputs/seed_$seed/$model
  done
  python -m experiments.factorization.evaluate --config configs/paper/evaluation.json \
    --runs-dir outputs/seed_$seed --output-dir outputs/seed_$seed/evaluation
done
```

The training-step analysis trains the same two recipes with checkpoints and then reads every checkpoint:

```bash
python -m experiments.factorization.train --config configs/paper/checkpointed_h.json
python -m experiments.factorization.train --config configs/paper/checkpointed_delta.json
python -m experiments.factorization.trajectory --config configs/paper/trajectory.json
```

The evaluation also scores the two baselines: LDA on the translated text, and frozen Qwen with a linear map. The latter also runs alone with `python -m experiments.baselines.frozen_linear_map`.

**Experiment 2: compositional control of genre and sentiment.** Train and evaluate the two models:

```bash
python -m experiments.composition.train --config configs/paper/composition_h.json
python -m experiments.composition.train --config configs/paper/composition_delta.json
python -m experiments.composition.evaluate --config configs/paper/composition_evaluation_h.json
python -m experiments.composition.evaluate --config configs/paper/composition_evaluation_delta.json
```

Training is not bit-reproducible: reruns of the same seed differ, and scores of the same weights move by a few documents between GPU types.

## Topic and language extension

A model with parallel topic and language residuals and a shared decoder, which writes in a chosen language about a chosen topic, is described in the appendix of the paper (Topic and Language Extension). Its code is in `extensions/two_latents/`:

```bash
python -u extensions/two_latents/translate_train.py
python -u extensions/two_latents/train_two_latents.py --config extensions/two_latents/main.json
python -u extensions/two_latents/group_grid.py
```

The first command translates the training documents into French, Spanish and Chinese. The second trains the two encoders and the shared decoder, and scores the two latents. The third writes texts for every pair of topic group and language and scores them.

## Evaluation

**Experiment 1.**

- *Topic accuracy* is the share of test documents whose largest coordinate of $\mu$ is the top LDA topic of the English original, for the English documents and separately for their German, French, Spanish and Chinese translations.
- *Language accuracy* is the accuracy of a linear probe that predicts a document's language from $\text{softmax}(\mu)$, with 5-fold cross-validation in which all five versions of a document fall into the same fold. Chance is 0.20, and lower means less language in the latent.
- *Top-k topic retrieval* is the share of test documents whose top LDA topic is among the $k$ largest coordinates of $\mu$.

**Experiment 2.** For every (genre, sentiment) cell the decoder writes 50 reviews from that genre's mean $\mu_g$ and that sentiment's mean $\mu_s$, both taken over the test reviews, and the two TF-IDF classifiers judge each review's genre and sentiment. The paper's regions:

- *Overlap*: genre accuracy on the Toys row, where sentiment was aligned; sentiment accuracy on the 5-star column, where genre was aligned; joint accuracy on their union.
- *Outside*: the same three scores on the other rows, the other columns, and the cells in neither.
- *All*: joint accuracy over all 33 cells.

## Outputs

- `experiments.factorization.train` writes `model.pt` (the trained tensors and the config), `history.json` (loss parts per step) and `test.json` (held-out loss and test scores per epoch) beneath its `output_dir`.
- `experiments.factorization.evaluate` writes `results.json` (top topic and top k per language, the language probe, and the floors of always answering the most common topics) and `environment.json` (the device and versions).
- `experiments.factorization.trajectory` writes `results.json` (topic accuracy and the language probe at every checkpoint), the t-SNE maps of $\mu$ in `features/maps/`, and the cache they come from in `features/`.
- `experiments.composition.train` writes `model.pt` (the trained tensors), `config.json` (every setting), `history.json` and `test.json`.
- `experiments.composition.evaluate` writes `scores.json` (the region scores under `regions`, the per-cell scores under `generation_per_cell`), `samples.json` (written reviews) and `features.npz` (the latent means of the test reviews).
- The extension writes its model to `extensions/two_latents/runs/main` and its scores and latents beside it; `group_grid.py` writes to `extensions/two_latents/runs/group_grid/`.

## Citation

```bibtex
@misc{papikyan2026larvae,
  title  = {LARVAE: Lightweight Aligned Residual Variational Autoencoders},
  author = {Papikyan, Levon and Lichtman, Elliot and Altabaa, Awni and Lafferty, John},
  year   = {2026},
}
```

## License

This code is licensed under the MIT License.
