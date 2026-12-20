"""Fetch pinned resources without constructing a model or requiring a GPU."""
from .encoders import ASSETS, model_directory


def verify_assets():
    for spec in ASSETS.values():
        model_directory(spec, offline=True)


def main():
    for spec in ASSETS.values():
        model_directory(spec, offline=False)
        print(spec["repository"], spec["revision"])


if __name__ == "__main__":
    main()
