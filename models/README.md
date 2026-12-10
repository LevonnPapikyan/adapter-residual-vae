# Trained models

Nothing in this folder is tracked. Each model folder holds `model.pt` (the kept epoch), `history.json` and `test.json`.

| Folder | What it is |
|---|---|
| `final_0.5b/{h,delta}` | Experiment 1, Qwen2.5-0.5B, seed 0 |
| `seeds/seed_{1..5}/{h,delta}` | Experiment 1, seeds 1 to 5 |
| `composition/seed_0/{h,delta}` | Experiment 2, the genre and sentiment pair; each folder also holds `config.json` |

The topic and language model of the extension keeps its weights next to its code: `extensions/two_latents/runs/main`.

`h` reads the latent from the adapter result (the adapted model's last hidden state); `delta` reads it from the adapter
residual (that state minus the frozen model's).
