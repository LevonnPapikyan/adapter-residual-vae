"""Experiment 2: compositional control of genre and sentiment on Amazon reviews.

Two encoder LoRAs on the frozen backbone read a genre residual and a sentiment residual (or the two adapted
states), each becomes its own latent and its own prefix position, and one decoder LoRA writes the review from
both. Genre is aligned only on the reviews of one sentiment, and sentiment only on the reviews of one genre.

- ``data``: the review splits, the two TF-IDF judges, and the alignment targets.
- ``model``: the two-latent model and its loss.
- ``config``: the command-line and JSON settings.
- ``download_reviews``, ``build_data``, ``train``, ``evaluate``: the commands.
"""
