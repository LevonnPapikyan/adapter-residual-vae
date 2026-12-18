# LARVAE: Lightweight Aligned Residual Variational Autoencoders

This repository contains the code associated with the paper *LARVAE: Lightweight Aligned Residual Variational Autoencoders*.

> ***Abstract.*** The hidden states of large language models (LLMs) encode rich semantic and stylistic attributes, yet these factors are deeply entangled within a single activation space. We introduce a simple and effective framework for isolating and controlling interpretable attributes of documents such as topic and language by adapting a frozen, pretrained LLM. Our approach builds a variational autoencoder (VAE) using lightweight LoRA adapters attached to a frozen Qwen2.5 backbone, which serves as an encoder and a prefix-conditioned decoder. To disentangle specific attributes, we align the latents to external reference distributions. However, instead of using the full adapted hidden state $h_{\text{LoRA}}$, we align the residual $\Delta h = h_{\text{LoRA}} - h_{\text{base}}$ of the adapted model relative to the frozen base model. As a case study, we show how the proposed LARVAE architecture separates topical information from language information when trained on English documents, enabling zero-shot cross-lingual topic transfer when presented with four unseen languages. The aligned latent also drives the English-only decoder to write on-topic text in four languages it was never trained on, prompted only by a short cue in the target language.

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

The corpus (20 Newsgroups) and the LDA teacher can be rebuilt from public sources into a new folder, since `data/` is read-only:

```bash
python -m experiments.data.corpus --data-dir outputs/data --download-if-missing
python -m experiments.data.teacher --config configs/paper/teacher.json --data-dir outputs/data --output-dir outputs/data
```

The first command downloads 20 Newsgroups through scikit-learn, cleans it and writes `corpus.json`; without `--data-dir` it instead checks a rebuild against the released `data/corpus.json`. The second fits the LDA teacher, `lda_octis.joblib`, and needs the OCTIS 20NewsGroup vocabulary and corpus (`vocabulary.txt` and `corpus.tsv` from [`preprocessed_datasets/20NewsGroup`](https://github.com/MIND-Lab/OCTIS/tree/master/preprocessed_datasets/20NewsGroup)) in `outputs/data/octis/`. The machine-translated test set, `translations.json`, is made on a GPU by `experiments.data.translations.regenerate_translations`. Every command below then takes `--data-dir outputs/data`. A rebuilt teacher or translation does not match the released files byte for byte, so scores can move by a few documents; the released files reproduce the reported numbers.

## Configuration

Training, evaluation, the training-step analysis and generation each take a JSON file through `--config PATH`. Command-line options override values in the file (`--seed 3`, `--output-dir outputs/x`, `--mu-from h`), and an unknown key is an error.

| Paper | Config key | Paper value |
|---|---|---|
| readout: adapter result $h_{\text{LoRA}}$ or adapter residual $\Delta h$ | `mu_from` | `"h"` or `"delta"` |
| alignment weight $\lambda$ | `lam` | `1.0` |
| KL weight $\beta$ | `beta` | `0.5` |
| LoRA rank (alpha is twice the rank) | `lora_rank` | `16` |
| latent dimension $K$ (LDA topics) | `num_topics` | `20` |
| AdamW learning rates | `lr_encoder_lora`, `lr_decoder_lora`, `lr_linear_maps` | `5e-5`, `2e-4`, `1e-3` |
| epochs and batch size | `num_epochs`, `batch_size` | `4`, `16` |
| encoder and decoder tokens | `encoder_max_tokens`, `decoder_max_tokens` | `512`, `128` |
| generation: texts per topic and language | `per_topic` | `10` |

`mu_from` is the only difference between the two models. The remaining keys:

- `base_model`, `teacher`, `min_words`: the language model, the LDA file in `data_dir`, and how many LDA words a training document needs.
- `val_frac`: the share of training documents held out to pick the epoch.
- `seed`, `data_dir`, `output_dir`, `device`, `log_every`: where and how a run goes.
- `checkpoint_steps` saves the trained tensors at the listed steps.
- `max_train_texts`, `max_test_docs`, `max_steps` (training), `max_docs` (evaluation and the training-step analysis) and `max_test_texts` (generation) shorten a run for testing. Left at their defaults they change nothing.

## Paper experiment configurations

**Training.** Train the adapter-result and adapter-residual models on Qwen2.5-0.5B:

```bash
python -m experiments.factorization.train --config configs/paper/factorization_h.json
python -m experiments.factorization.train --config configs/paper/factorization_delta.json
```

**Zero-shot cross-lingual topic transfer (Table 2, Figure 3).** The paper reports the mean and standard deviation over seeds 1 to 5. Each seed uses the same configs with `--seed`, each pair in its own folder, and the evaluation scores the pair:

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

`--runs-dir models/seeds/seed_N` scores a released pair instead, and without `--runs-dir` the evaluation scores the released seed 0 pair in `models/final_0.5b`. The evaluation also scores the baselines of Table 2: always the most common topic, LDA on the translated text, and frozen Qwen with a linear map. The last one also runs alone with `python -m experiments.baselines.frozen_linear_map`.

**Training dynamics (Figures 2b and 4).** Train the same two recipes with checkpoints, then read every checkpoint on the test documents:

```bash
python -m experiments.factorization.train --config configs/paper/checkpointed_h.json
python -m experiments.factorization.train --config configs/paper/checkpointed_delta.json
python -m experiments.factorization.trajectory --config configs/paper/trajectory.json
```

This is seed 0, the run of Figure 4, whose panels are the PCA maps of $\mu$ at steps 50, 200, 825 and 2,200 in `outputs/checkpointed/features/maps/`. Figure 2b averages seeds 1 to 5, each trained and read in its own folder:

```bash
for seed in 1 2 3 4 5; do
  for model in h delta; do
    python -m experiments.factorization.train --config configs/paper/checkpointed_$model.json \
      --seed $seed --output-dir outputs/checkpointed_$seed/$model
  done
  python -m experiments.factorization.trajectory --config configs/paper/trajectory.json \
    --runs-dir outputs/checkpointed_$seed --output-dir outputs/checkpointed_$seed
done
```

**Cross-lingual generation (Table 1).** Each released pair of seeds 1 to 5 writes in the five languages, and the table is their mean and standard deviation:

```bash
for seed in 1 2 3 4 5; do
  python -m experiments.factorization.generate --config configs/paper/generation.json \
    --runs-dir models/seeds/seed_$seed --seed $seed --output-dir outputs/generation/seed_$seed
done
python -m experiments.factorization.generation_table outputs/generation/seed_{1,2,3,4,5}
python -m experiments.factorization.judge_ceiling
```

Nothing is trained. For each LDA topic, the latent is the mean of the sampled $z$ of the English test posts whose top LDA topic it is, and the decoder writes 10 texts of 96 tokens from it in each language. English is written from the latent alone; German, French, Spanish and Chinese are written after a short cue in that language, placed after the latent's prefix ("Der Text handelt von", "Le texte parle de", "El texto trata sobre", "这篇文章是关于"). Each text is translated back to English with Marian (`Helsinki-NLP/opus-mt-{de,fr,es,zh}-en`, downloaded on first use) and read by the English LDA. `judge_ceiling` reads the English test posts themselves, cut to 96 tokens, with the same judge: the 81.5% in the paper. It needs no GPU.

Training is not bit-reproducible: reruns of the same seed differ, and scores of the same weights move by a few documents between GPU types. Generation samples on the GPU, so its texts can also differ between GPU types.

## Evaluation

**Topic transfer** (1,000 English test documents and their translations).

- *Topic accuracy* is the share of documents whose largest coordinate of $\mu$ is the top LDA topic of the English original, for the English documents and separately for their German, French, Spanish and Chinese translations.
- *Language accuracy* is the accuracy of a linear probe ($\ell_2$-regularized logistic regression) that predicts a document's language from $\text{softmax}(\mu)$, with 5-fold cross-validation in which all five versions of a document fall into the same fold. Chance is 0.20, and lower means less language in the latent.

**Generation** (200 texts per language, 10 per topic).

- *Top-1* is the share of texts whose back-translation has the topic they were written from as the English LDA's top topic, and *Top-3* the share where it is among the LDA's three most likely topics. Chance is 0.05 and 0.15.
- *In language* is the share of texts written in the language asked for, read from Chinese characters or the most frequent stopwords.

## Outputs

- `experiments.factorization.train` writes `model.pt` (the trained tensors and the config), `history.json` (loss parts per step) and `test.json` (held-out loss and test scores per epoch) beneath its `output_dir`.
- `experiments.factorization.evaluate` writes `results.json` (topic accuracy per language as counts of the 1,000 documents, top-k counts, the language probe, and the floors of always answering the most common topics) and `environment.json` (the device and versions).
- `experiments.factorization.trajectory` writes `results.json` (topic accuracy and the language probe at every checkpoint), $\mu$ of the 5,000 test texts at every checkpoint in `features/{h,delta}/`, and the maps of $\mu$ at the steps in `map_steps` in `features/maps/`: its first two principal components, one PCA per step, with each component's largest loading positive.
- `experiments.factorization.generate` writes `results.json` (for each model and cue: Top-1, Top-3, texts in the asked language and the languages found, out of 200), `samples.json` (one text per topic and cue with its back-translation), `written.json` (every text and its back-translation) and `environment.json`.
- `experiments.factorization.generation_table` prints Table 1, and with `--output` also writes it as JSON. `experiments.factorization.judge_ceiling` writes `judge_ceiling.json`.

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
