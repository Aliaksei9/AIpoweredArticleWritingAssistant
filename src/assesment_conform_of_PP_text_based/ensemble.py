"""The whole-corpus validated additive/topic neural architecture."""
from copy import deepcopy
import math

import numpy as np
from sklearn.base import BaseEstimator,RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
import torch
from torch import nn

from .features import FEATURE_DIMENSIONS
from .neural_network import TorchMLPRegressor, training_settings, training_device


ADDITIVE_EPOCHS = 35
FIRST_AVERAGED_EPOCH = ADDITIVE_EPOCHS * 3 // 4
ENSEMBLE_WEIGHTS = (.5, .25, .25)


class AdditiveFeatureScaler:
    def fit(self,x):
        self.split=FEATURE_DIMENSIONS//2
        self.document_scaler=StandardScaler().fit(x[:,:self.split])
        self.topic_scaler=StandardScaler().fit(x[:,self.split:]);self.topic_scale=.25
        return self

    def transform(self,x):
        return np.column_stack([self.document_scaler.transform(x[:,:self.split]),
            self.topic_scaler.transform(x[:,self.split:])*self.topic_scale]).astype(np.float32)


class AdditivePopularityNetwork(nn.Module):
    def __init__(self):
        super().__init__();self.document_dimensions=FEATURE_DIMENSIONS//2
        self.document=nn.Sequential(nn.Linear(self.document_dimensions,256),nn.GELU(),nn.Dropout(.5),
            nn.Linear(256,128),nn.GELU(),nn.Dropout(.5))
        self.document_output=nn.Linear(128,1)
        self.topic_output=nn.Linear(self.document_dimensions,1,bias=False)

    def forward(self,x):
        value=self.document_output(self.document(x[:,:self.document_dimensions]))+self.topic_output(x[:,self.document_dimensions:])
        return 10.*torch.tanh(value.squeeze(-1))


class AdditiveTextRegressor:
    def __init__(self, seed=42, num_threads=4):
        self.seed = seed
        self.num_threads = num_threads

    def fit(self, x, y):
        preprocessing = AdditiveFeatureScaler().fit(x)
        device = training_device()
        inputs = torch.from_numpy(preprocessing.transform(x)).to(device)
        expected = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(device)

        with training_settings(self.seed, self.num_threads, device) as generator:
            network = AdditivePopularityNetwork().to(device)
            optimizer = torch.optim.AdamW(
                network.parameters(), lr=.0005, weight_decay=.2, fused=device.type == "cuda",
            )
            average = None
            averaged = 0
            history = []
            for epoch in range(ADDITIVE_EPOCHS):
                angle = math.pi * epoch / (ADDITIVE_EPOCHS - 1)
                rate = .0005 * (.05 + .95 * .5 * (1 + math.cos(angle)))
                for group in optimizer.param_groups:
                    group["lr"] = rate
                network.train()
                order = torch.randperm(len(inputs), generator=generator, device=device)
                total = 0.
                for start in range(0, len(inputs), 128):
                    ids = order[start:start + 128]
                    optimizer.zero_grad(set_to_none=True)
                    loss = ((network(inputs[ids]) - expected[ids]) ** 2).mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite neural loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
                    optimizer.step()
                    total += float(loss.detach()) * len(ids)

                if epoch >= FIRST_AVERAGED_EPOCH:
                    if average is None:
                        average = deepcopy(network)
                    else:
                        with torch.no_grad():
                            for a, b in zip(average.parameters(), network.parameters()):
                                a.add_((b - a) / (averaged + 1))
                    averaged += 1
                history.append(dict(epoch=epoch + 1, train_loss=total / len(inputs)))
            self.network_ = average.cpu().eval()

        self.preprocessing = preprocessing
        self.history_ = history
        self.training_device_ = str(device)
        return self

    def predict(self, x):
        self.network_.eval()
        inputs = torch.from_numpy(self.preprocessing.transform(x))
        with torch.inference_mode():
            return self.network_(inputs).numpy().astype(float)


class TextPopularityEnsemble(RegressorMixin, BaseEstimator):
    name = "neural_network"
    strategy = "additive_ensemble"

    def __init__(self, seed=42, num_threads=4):
        self.seed = seed
        self.num_threads = num_threads

    def __sklearn_is_fitted__(self):
        return len(getattr(self, "components_", ())) == len(ENSEMBLE_WEIGHTS)

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != FEATURE_DIMENSIONS or y.shape != (len(x),) or not len(x):
            raise ValueError("Invalid text training shapes")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.abs(y) > 10):
            raise ValueError("Invalid text training values")

        components = [AdditiveTextRegressor(self.seed, self.num_threads).fit(x, y)]
        for seed in (self.seed, self.seed + 31):
            model = TorchMLPRegressor(seed=seed, num_threads=self.num_threads)
            components.append(model.fit(x, y))
        self.n_features_in_ = x.shape[1]
        self.history_ = components[0].history_
        self.components_ = components
        return self

    def predict(self, x):
        check_is_fitted(self)
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Invalid text features")
        if not len(x):
            return np.empty(0, dtype=float)

        result = np.average(
            [model.predict(x) for model in self.components_], axis=0, weights=ENSEMBLE_WEIGHTS
        )
        if not np.isfinite(result).all():
            raise RuntimeError("Invalid popularity prediction")
        return np.clip(result, -10., 10.)
