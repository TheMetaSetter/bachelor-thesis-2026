"""Load the project token and configure the Kaggle API client."""

import os
from pathlib import Path

from src.cli import _load_dotenv


def main() -> None:
    _load_dotenv(Path(__file__).resolve().parent)
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("Set KAGGLE_API_TOKEN in .env.")

    from kaggle.api.kaggle_api_extended import KaggleApi

    client = KaggleApi()
    client.authenticate()
    print("Kaggle client configured for this process.")


if __name__ == "__main__":
    main()
