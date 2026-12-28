import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from qkd import data

DEGREE = 5
OFFSET_KM = 0.3
SHORT_SEARCH = 55
THRESHOLD_KM = {"bb84": {"MLP": 3.0, "CUT": 0.25}, "mdi": {"MLP": 4.0, "CUT": 0.5}}


class CutoffPolynomial:
    def __init__(self, training_points):
        curves, first = np.unique(training_points["curve"], return_index=True)
        channels = data.subset(training_points, first)
        X = self.channel_inputs(channels["Y0"], channels["ed"], channels["N"])
        cutoff = channels["cutoff_km"]
        self.pipeline = self.build().fit(X, cutoff)
        self.low, self.high = 0.5 * float(cutoff.min()), 1.5 * float(cutoff.max())
        scaler, powers, ridge = (step for _, step in self.pipeline.steps)
        self.mean, self.scale = scaler.mean_, scaler.scale_
        self.powers, self.coefficients, self.intercept = powers.powers_, ridge.coef_, float(ridge.intercept_)
        held_out = cross_val_predict(self.build(), X, cutoff, cv=KFold(5, shuffle=True, random_state=0))
        self.training_cutoffs = self.clip(held_out)[np.searchsorted(curves, training_points["curve"])]

    @staticmethod
    def build():
        return make_pipeline(StandardScaler(), PolynomialFeatures(DEGREE), Ridge(alpha=1e-6))

    @staticmethod
    def channel_inputs(Y0, ed, N):
        return np.column_stack([np.log10(Y0), ed, np.log10(N)])

    def clip(self, cutoff):
        return np.clip(cutoff, self.low, self.high)

    def raw(self, Y0, ed, N):
        return self.pipeline.predict(self.channel_inputs(Y0, ed, N))

    def __call__(self, Y0, ed, N):
        return self.clip(self.raw(Y0, ed, N))

    def one(self, Y0, ed, N):
        z = (np.array([np.log10(Y0), ed, np.log10(N)]) - self.mean) / self.scale
        terms = np.prod(z[None, :] ** self.powers, axis=1)
        return min(max(float(terms @ self.coefficients + self.intercept), self.low), self.high)


def cutoff_inputs(L, cutoff):
    return np.column_stack([L / cutoff, np.log10(np.maximum(cutoff - L, 0.0) + OFFSET_KM)])


def search(protocol, start, L, Y0, ed, N, evaluations=None, seed=0):
    if protocol.rate(start, L, Y0, ed, N) <= 0.0:
        settings, rate, n = protocol.search.search_from_scratch(L, Y0, ed, N, seed=int(seed))
        return settings, rate if settings is not None else 0.0, n + 1, True
    if evaluations is None:
        settings, rate, n = protocol.search.local_search(start, L, Y0, ed, N)
    else:
        settings, rate, n = protocol.search.short_search(start, L, Y0, ed, N, evaluations)
    return settings, float(rate), int(n), False


class GatedSelector:
    def __init__(self, protocol, training_points, predictor):
        X = data.inputs_of(training_points)
        self.protocol, self.predictor = protocol, predictor
        self.low, self.high = X.min(0), X.max(0)
        self.cutoff = CutoffPolynomial(training_points)
        self.threshold = THRESHOLD_KM[protocol.name]["MLP"]

    def __call__(self, Y0, ed, N, L, evaluations=None):
        x = data.inputs(Y0, ed, N, L)[0]
        settings = np.clip(self.predictor.one(x), self.protocol.low, self.protocol.high)
        rate = self.protocol.rate(settings, L, Y0, ed, N)
        checks = dict(range=bool(np.any((x < self.low) | (x > self.high))),
                      distance=bool(self.cutoff.one(Y0, ed, N) - L <= self.threshold),
                      formula=bool(rate <= 0.0))
        if any(checks.values()):
            settings, rate, _, _ = search(self.protocol, settings, L, Y0, ed, N, evaluations)
        return settings, rate, checks
