"""Variational autoencoder model and training scaffold.

Train only on normal traffic. A useful anomaly score can be based on negative
evidence lower bound (negative ELBO) evaluated on held-out examples.
"""


def train() -> None:
    """Train the VAE and save its model checkpoint."""
    raise NotImplementedError("VAE training is not implemented yet.")


if __name__ == "__main__":
    raise SystemExit("VAE training is a scaffold and is not runnable yet.")
