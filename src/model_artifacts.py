"""Publish complete model files with a same-filesystem atomic replacement."""

from pathlib import Path
from tempfile import TemporaryDirectory


def write_artifact(path, write):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        write(staged)
        staged.replace(destination)
