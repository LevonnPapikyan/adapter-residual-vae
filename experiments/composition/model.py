"""The two-latent model of Experiment 2 and its loss.

    review --> genre LoRA     --> readout_g --> mu_g, log sigma_g^2 --> z_g --\
           --> sentiment LoRA --> readout_s --> mu_s, log sigma_s^2 --> z_s ---> two prefix positions --> decoder LoRA
           --> no LoRA        --> h_off (subtracted from both readouts when mu_from = "delta")

The genre side is ``TopicVAE`` itself (its encoder, heads and prefix map, with ``num_topics`` genres); this class adds
the sentiment encoder, its heads, and a second prefix map, and reads the decoder after both prefix positions.

Loss per batch::

    mean over reviews of (rec + beta (KL_g + KL_s)) / T  +  lam * CE_g  +  lam * CE_s

``CE_g = -sum_k y_g,k log softmax(mu_g)_k`` is taken over the reviews of the genre slice only and ``CE_s`` over the
reviews of the sentiment slice only. With ``align_mean = "slice"`` (the paper's runs) each term is the mean over the
reviews it applies to, so both weigh ``lam`` whatever share of the batch they cover, and a batch with none of a term's
reviews gives that term 0. With ``"batch"`` each term is the mean over the whole batch, which weighs it by its share.

With ``sphere_tau > 0`` each latent mean is projected onto the sphere of that radius before anything uses it (the
alignment softmax, the KL term, the sampled ``z`` and the evaluation). Default 0: no projection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from core.factorization.adaptation import apply_lora
from core.factorization.config import TopicVAEConfig
from core.factorization.model import LOGVAR_INIT, LOGVAR_MAX, LOGVAR_MIN, ReconstructionOutput, TopicVAE
from core.factorization.objective import ObjectiveOutput, alignment_to_teacher, standard_normal_rate
from core.factorization.posterior import last_token_state, sample_z

ALIGN_MEANS = ("slice", "batch")


def to_sphere(mu: torch.Tensor, *, tau: float) -> torch.Tensor:
    """``mu`` projected onto the sphere of radius ``tau``; unchanged when ``tau`` is 0."""

    return tau * mu / (mu.norm(dim=-1, keepdim=True) + 1e-6) if tau > 0 else mu


def to_sphere_np(x: np.ndarray, *, tau: float) -> np.ndarray:
    """``to_sphere`` for numpy rows."""

    return tau * x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6) if tau > 0 else x


def alignment_over_slice(*, target: torch.Tensor, mu: torch.Tensor, align_mean: str) -> torch.Tensor:
    """Cross-entropy of ``softmax(mu)`` under ``target``, averaged over the rows whose target is not all zero
    (``"slice"``) or over every row (``"batch"``). Zero, with the graph kept, when no row has a target."""

    per_row = alignment_to_teacher(theta=target, mu=mu)
    if align_mean == "batch":
        return per_row.mean()
    has_target = target.sum(1) > 0
    return per_row[has_target].mean() if bool(has_target.any()) else per_row.sum() * 0.0


@dataclass(frozen=True)
class Objective(ObjectiveOutput):
    """``align`` is the genre alignment, ``align_sentiment`` the sentiment one, ``rate`` the sum of the two KLs."""

    align_sentiment: float = 0.0

    def stats(self) -> dict[str, float]:
        return {**super().stats(), "align_sentiment": self.align_sentiment}


class GenreSentimentVAE(TopicVAE):
    """``TopicVAE`` (the genre side) plus a sentiment encoder, its heads and a second prefix position.

    Parameters
    ----------
    config:
        The model settings; ``num_topics`` is the number of genres.
    num_genres, num_sentiments:
        From the judges; ``num_genres`` must equal ``config.num_topics``.
    align_mean, sphere_tau:
        See the module docstring.
    """

    def __init__(
        self,
        *,
        config: TopicVAEConfig,
        num_genres: int,
        num_sentiments: int,
        align_mean: str = "slice",
        sphere_tau: float = 0.0,
    ) -> None:
        if not config.train_encoder_lora:
            raise ValueError("The two-latent model needs trained encoder LoRAs (train_encoder_lora=True).")
        if config.num_topics != num_genres:
            raise ValueError(f"num_topics must be the number of genres ({num_genres}), got {config.num_topics}.")
        if align_mean not in ALIGN_MEANS:
            raise ValueError(f"align_mean must be one of {ALIGN_MEANS}, got {align_mean!r}.")
        if sphere_tau < 0:
            raise ValueError(f"sphere_tau must be non-negative, got {sphere_tau!r}.")
        # The genre side first, then the sentiment side: this order fixes the order of the random draws.
        super().__init__(config=config)
        self.num_genres, self.num_sentiments = num_genres, num_sentiments
        self.align_mean, self.sphere_tau = align_mean, float(sphere_tau)
        backbone = AutoModel.from_pretrained(config.base_model, dtype=torch.bfloat16).requires_grad_(False)
        self.sentiment_backbone = apply_lora(backbone, lora=config.lora)
        self.sentiment_mu_head = nn.Linear(self.hidden_size, num_sentiments)
        self.sentiment_logvar_head = nn.Linear(self.hidden_size, num_sentiments)
        self.sentiment_to_prefix = nn.Linear(num_sentiments, self.hidden_size)
        nn.init.zeros_(self.sentiment_logvar_head.weight)
        nn.init.constant_(self.sentiment_logvar_head.bias, LOGVAR_INIT)
        token_std = self.generator.get_input_embeddings().weight.float().std().item()
        nn.init.normal_(self.sentiment_to_prefix.weight, std=token_std / math.sqrt(num_sentiments))
        nn.init.zeros_(self.sentiment_to_prefix.bias)

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Both encoder LoRAs share the encoder learning rate."""

        groups: dict[str, list[nn.Parameter]] = {"encoder_lora": [], "decoder_lora": [], "linear_maps": []}
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if "lora_" not in name:
                groups["linear_maps"].append(parameter)
            elif name.startswith(("posterior_backbone.", "sentiment_backbone.")):
                groups["encoder_lora"].append(parameter)
            else:
                groups["decoder_lora"].append(parameter)
        return groups

    def encode(self, *, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """The moments of both latents, ``[batch, genres]`` and ``[batch, sentiments]``."""

        input_ids, attention_mask = self.tokenize(texts=texts, max_tokens=self.config.encoder_max_tokens)
        with torch.set_grad_enabled(self.training):
            state_genre = self.backbone_state(input_ids=input_ids, attention_mask=attention_mask)
            hidden = self.sentiment_backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
            state_sentiment = last_token_state(hidden_states=hidden, attention_mask=attention_mask)
        if self.config.mu_from == "delta":
            with torch.no_grad(), self.posterior_backbone.disable_adapter():
                state_off = self.backbone_state(input_ids=input_ids, attention_mask=attention_mask)
            state_genre, state_sentiment = state_genre - state_off, state_sentiment - state_off
        return {
            "mu_genre": to_sphere(self.mu_head(state_genre), tau=self.sphere_tau),
            "logvar_genre": self.logvar_head(state_genre).clamp(LOGVAR_MIN, LOGVAR_MAX),
            "mu_sentiment": to_sphere(self.sentiment_mu_head(state_sentiment), tau=self.sphere_tau),
            "logvar_sentiment": self.sentiment_logvar_head(state_sentiment).clamp(LOGVAR_MIN, LOGVAR_MAX),
        }

    def prefixes(self, *, z_genre: torch.Tensor, z_sentiment: torch.Tensor) -> torch.Tensor:
        """``[batch, 2, hidden]``: the genre prefix, then the sentiment prefix."""

        return torch.stack([self.z_to_prefix(z_genre), self.sentiment_to_prefix(z_sentiment)], 1)

    def decode_nll(self, *, z_genre: torch.Tensor, z_sentiment: torch.Tensor, texts: Sequence[str]) -> ReconstructionOutput:
        """``-log p(x | z_g, z_s)`` summed over each review's tokens; position 1 predicts token 0."""

        input_ids, attention_mask = self.tokenize(texts=texts, max_tokens=self.config.decoder_max_tokens)
        embeddings = self.generator.get_input_embeddings()(input_ids)
        inputs = torch.cat([self.prefixes(z_genre=z_genre, z_sentiment=z_sentiment).to(embeddings.dtype), embeddings], 1)
        mask = torch.cat([attention_mask.new_ones(len(input_ids), 2), attention_mask], 1)
        logits = self.generator(inputs_embeds=inputs, attention_mask=mask).logits[:, 1:-1].float()
        token_nll = F.cross_entropy(logits.transpose(1, 2), input_ids, reduction="none")
        return ReconstructionOutput(nll=(token_nll * attention_mask).sum(1), num_tokens=attention_mask.sum(1).float())

    def training_objective(self, *, texts: Sequence[str], theta: torch.Tensor) -> Objective:
        """``theta`` is ``[batch, genres + sentiments]``: the genre target (zero outside its slice), then the sentiment one."""

        moments = self.encode(texts=texts)
        z_genre = sample_z(mu=moments["mu_genre"], logvar=moments["logvar_genre"])
        z_sentiment = sample_z(mu=moments["mu_sentiment"], logvar=moments["logvar_sentiment"])
        reconstruction = self.decode_nll(z_genre=z_genre, z_sentiment=z_sentiment, texts=texts)
        rate = standard_normal_rate(mu=moments["mu_genre"], logvar=moments["logvar_genre"]) + standard_normal_rate(
            mu=moments["mu_sentiment"], logvar=moments["logvar_sentiment"]
        )
        ng = self.num_genres
        align_genre = alignment_over_slice(target=theta[:, :ng], mu=moments["mu_genre"], align_mean=self.align_mean)
        align_sentiment = alignment_over_slice(target=theta[:, ng:], mu=moments["mu_sentiment"], align_mean=self.align_mean)
        objective = self.config.objective
        mean_tokens = reconstruction.num_tokens.mean()
        loss = (reconstruction.nll + objective.beta * rate).mean() / mean_tokens + objective.lam * (align_genre + align_sentiment)
        return Objective(
            loss=loss,
            rec=reconstruction.nll.mean().item() / mean_tokens.item(),
            align=align_genre.item(),
            rate=rate.mean().item(),
            align_sentiment=align_sentiment.item(),
        )

    @torch.no_grad()
    def write(self, *, z_genre: torch.Tensor, z_sentiment: torch.Tensor, max_new_tokens: int = 96) -> list[str]:
        """Let the decoder write from the two prefixes (sampling, top-k 50)."""

        prefix = self.prefixes(z_genre=z_genre.to(self.device), z_sentiment=z_sentiment.to(self.device)).to(torch.bfloat16)
        output = self.generator.generate(
            inputs_embeds=prefix,
            attention_mask=torch.ones(prefix.shape[:2], device=self.device, dtype=torch.long),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=50,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)
