"""Train and persist an assessment model; predict from text and topic only."""

from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO

import joblib
from joblib import numpy_pickle
from sklearn.utils.validation import check_is_fitted

from src.assesment_conform_of_PP_metric_based import AssesmentConformPPmetricsBased
from src.database.model_embedding import MODEL_NAME
from src.database.embedding_config import EMBEDDING_SIGNATURE
from src.model_artifacts import write_artifact

from .features import FEATURE_DIMENSIONS, FEATURE_VERSION, TextTopicEncoder


def load_text_artifact(path: str | Path | BinaryIO, *, legacy_classes=None):
    """Load text artifacts and resolve the names recorded by retired model classes."""
    class_map = {"NeuralNetworkModel": SimpleNamespace, **(legacy_classes or {})}

    class TextArtifactUnpickler(numpy_pickle.NumpyUnpickler):
        def find_class(self, module, name):
            if module == f"{__package__}.model_classes" and name in class_map:
                return class_map[name]
            return super().find_class(module, name)

    context = nullcontext(path) if hasattr(path, "read") else Path(path).open("rb")
    with context as raw:
        filename = str(getattr(raw, "name", ""))
        if hasattr(numpy_pickle, "_validate_fileobject_and_memmap"):
            with numpy_pickle._validate_fileobject_and_memmap(raw, filename, None) as (stream, _):
                if isinstance(stream, str):
                    return joblib.load(stream)
                return TextArtifactUnpickler(filename, stream, ensure_native_byte_order=True).load()

        with numpy_pickle._read_fileobject(raw, filename, None) as stream:
            if isinstance(stream, str):
                return joblib.load(stream)
            return TextArtifactUnpickler(filename, stream).load()


class AssesmentConformPPtextBased:
    ARTIFACT_VERSION = 2

    def __init__(self, *, encoder: TextTopicEncoder | None = None, seed: int = 42,
                 num_threads: int = 4):
        from .ensemble import TextPopularityEnsemble

        self.encoder = encoder or TextTopicEncoder()
        self.model = TextPopularityEnsemble(seed=seed, num_threads=num_threads)
        self.metadata: dict = {}

    def __setstate__(self, state):
        legacy_model = state.get("model")
        if isinstance(legacy_model, SimpleNamespace):
            from .ensemble import TextPopularityEnsemble

            model = legacy_model.estimator
            if not isinstance(model, TextPopularityEnsemble):
                model.name = TextPopularityEnsemble.name
                model.strategy = getattr(legacy_model, "strategy", "standard")
            state["model"] = model
        self.__dict__.update(state)

    def train(self, texts, topics, scores, text_embeddings=None):
        """scores are labels from module 2, never prediction features."""
        features = self.encoder.transform(texts, topics, text_embeddings)
        return self.train_features(features, scores)

    def train_features(self, features, scores):
        self.model.fit(features, scores)
        self.metadata.update(
            trained_at=datetime.now(timezone.utc).isoformat(),
            training_rows=len(scores),
            target_formula_version=AssesmentConformPPmetricsBased.FORMULA_VERSION,
            target_formula_parameters=asdict(AssesmentConformPPmetricsBased()),
            model_parameters=self.model.get_params(),
            text_strategy=getattr(self.model, "strategy", self.model.name),
        )
        return self

    def predict(self, texts, topics) -> list[float]:
        return self.model.predict(self.encoder.transform(texts, topics)).tolist()

    def assess(self, text: str, topic: str) -> float:
        return self.predict([text], [topic])[0]

    def save(self, path: str | Path) -> None:
        if self.encoder.model_name != MODEL_NAME:
            raise ValueError(f"Assessment requires configured embedding model {MODEL_NAME}")
        if getattr(self.encoder,'embedding_signature',self.encoder.model_name)!=EMBEDDING_SIGNATURE:
            raise ValueError('Embedding configuration changed; recompute vectors and retrain models')
        check_is_fitted(self.model)
        payload = dict(artifact_version=self.ARTIFACT_VERSION,
                       feature_version=FEATURE_VERSION,
                       feature_dimensions=FEATURE_DIMENSIONS,
                       embedding_model=self.encoder.model_name,
                       embedding_signature=EMBEDDING_SIGNATURE,
                       model_name=self.model.name, assessment=self)
        write_artifact(path, lambda staged: joblib.dump(payload, staged, compress=3))

    @classmethod
    def load(cls, path: str | Path | BinaryIO):
        payload = load_text_artifact(path)
        if (payload.get("artifact_version") not in (1, cls.ARTIFACT_VERSION)
                or payload.get("feature_version") != FEATURE_VERSION
                or payload.get("feature_dimensions") != FEATURE_DIMENSIONS):
            raise ValueError("Incompatible model artifact or feature format")
        assessment = payload.get("assessment")
        if (not isinstance(assessment, cls)
                or payload.get("embedding_model") != MODEL_NAME
                or assessment.encoder.model_name != payload.get("embedding_model")
                or payload.get('embedding_signature',payload.get('embedding_model'))!=EMBEDDING_SIGNATURE
                or getattr(assessment.encoder,'embedding_signature',assessment.encoder.model_name)!=EMBEDDING_SIGNATURE):
            raise ValueError("Invalid assessment artifact")
        from .ensemble import TextPopularityEnsemble

        if not isinstance(assessment.model, TextPopularityEnsemble):
            raise ValueError("Text assessment requires an ensemble artifact; retrain the text model")
        if assessment.model.name != payload.get("model_name"):
            raise ValueError("Invalid assessment artifact")
        if assessment.metadata.get("target_formula_version") != AssesmentConformPPmetricsBased.FORMULA_VERSION:
            raise ValueError("Outdated metric formula in text model; recalculate DB scores and retrain modules 3/4")
        return assessment
