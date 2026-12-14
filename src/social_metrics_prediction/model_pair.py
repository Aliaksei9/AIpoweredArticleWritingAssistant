"""Publish and load social forecasts with their exact text-assessment model."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from src.assesment_conform_of_PP_text_based import AssesmentConformPPtextBased
from src.model_artifacts import write_artifact


DEFAULT_TEXT_MODEL = Path('artifacts/text_models/neural_network.joblib')


def save_model_pair(social, text, *, destination, text_export=None):
    if text_export is not None and Path(destination).resolve() == Path(text_export).resolve():
        raise ValueError('The bundle and the text export require distinct paths')
    with TemporaryDirectory() as directory:
        staged_text = Path(directory) / 'text.joblib'
        text.save(staged_text)
        artifact = staged_text.read_bytes()

    social.paired_text_artifact = artifact
    social.metadata['text_model_sha256'] = sha256(artifact).hexdigest()
    social.save(destination)
    if text_export is not None:
        write_artifact(text_export, lambda path: path.write_bytes(artifact))


def load_paired_text(social, *, fallback=DEFAULT_TEXT_MODEL, override=None):
    original = getattr(social, 'paired_text_artifact', None)
    artifact = (original if override is None and original is not None
                else Path(override if override is not None else fallback).read_bytes())
    expected = social.metadata.get('text_model_sha256')
    if expected and sha256(artifact).hexdigest() != expected:
        raise ValueError('Text model differs from the social forecast training bundle')
    return AssesmentConformPPtextBased.load(BytesIO(artifact))
