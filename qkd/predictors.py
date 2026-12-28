import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

FULL = dict(epochs=120, batch=256, trees=200, leaf=1, neighbors=3, rounds=600, learning_rate=0.05, leaves=63,
            seeds=5, wrong_input_points=2400)
QUICK = dict(epochs=6, batch=256, trees=30, leaf=3, neighbors=5, rounds=40, learning_rate=0.15, leaves=31,
             seeds=2, wrong_input_points=96)
FAMILIES = ["MLP", "RandomForest", "HistGB", "KNN"]
SINGLE_RUN = ("HistGB", "KNN")


def seeds_of(family, config):
    return range(1 if family in SINGLE_RUN else config["seeds"])


def build(family, seed, config):
    if family == "MLP":
        return MLPRegressor(hidden_layer_sizes=(400, 200), activation="relu", solver="adam", batch_size=config["batch"],
                            learning_rate_init=1e-3, alpha=1e-4, random_state=seed)
    if family == "RandomForest":
        return RandomForestRegressor(n_estimators=config["trees"], min_samples_leaf=config["leaf"], max_features=1.0,
                                     n_jobs=-1, random_state=seed)
    if family == "KNN":
        return KNeighborsRegressor(n_neighbors=config["neighbors"], weights="distance", n_jobs=-1)
    return MultiOutputRegressor(HistGradientBoostingRegressor(
        max_iter=config["rounds"], learning_rate=config["learning_rate"], max_leaf_nodes=config["leaves"],
        min_samples_leaf=10, l2_regularization=0.0, early_stopping=False, random_state=seed))


class Predictor:
    def __init__(self, family, seed, config, X, Y):
        self.input_mean, self.input_scale = X.mean(0), X.std(0)
        self.output_mean, self.output_scale = Y.mean(0), Y.std(0)
        X = (X - self.input_mean) / self.input_scale
        Y = (Y - self.output_mean) / self.output_scale
        self.model = build(family, seed, config)
        if family == "MLP":
            for _ in range(config["epochs"]):
                self.model.partial_fit(X, Y)
        else:
            self.model.fit(X, Y)

    def __call__(self, X):
        return self.model.predict((X - self.input_mean) / self.input_scale) * self.output_scale + self.output_mean

    def one(self, x):
        h = (x - self.input_mean) / self.input_scale
        for weights, bias in zip(self.model.coefs_[:-1], self.model.intercepts_[:-1]):
            h = np.maximum(h @ weights + bias, 0.0)
        return (h @ self.model.coefs_[-1] + self.model.intercepts_[-1]) * self.output_scale + self.output_mean
