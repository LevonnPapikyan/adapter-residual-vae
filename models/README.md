# Trained models

Nothing in this folder is tracked. Each model folder holds `model.pt` (the kept epoch), `history.json` and `test.json`.

| Folder | What it is |
|---|---|
| `final_0.5b/{h,delta}` | Qwen2.5-0.5B, seed 0 (Figure 2a) |
| `seeds/seed_{1..5}/{h,delta}` | the same recipe, seeds 1 to 5 (Tables 1 and 2, Figure 3) |

Figures 2b and 4 come from separate runs of the same recipe that save checkpoints; the main README shows how to
train them.

`h` reads the latent from the adapter result $h_{\text{LoRA}}$ (the adapted model's last hidden state); `delta` reads it
from the adapter residual $\Delta h = h_{\text{LoRA}} - h_{\text{base}}$ (that state minus the frozen model's).
