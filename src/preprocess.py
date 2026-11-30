"""Preprocessing entry point for UNSW-NB15 and home-network features.

Planned steps: one-hot encode categorical columns, apply log1p to skewed
numeric columns, and fit scaling parameters using normal training rows only.
"""


def preprocess_unsw() -> None:
    """Load, transform, and save UNSW-NB15 train/test features."""
    raise NotImplementedError("UNSW-NB15 preprocessing is not implemented yet.")


def preprocess_home() -> None:
    """Load, transform, and save home-network train/test features."""
    raise NotImplementedError("Home-network preprocessing is not implemented yet.")


if __name__ == "__main__":
    raise SystemExit(
        "Preprocessing is a scaffold. Implement the dataset workflow before running."
    )