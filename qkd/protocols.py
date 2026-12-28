from dataclasses import dataclass

import numpy as np

from qkd import keyrate_bb84, keyrate_mdi, search_bb84, search_mdi


@dataclass(frozen=True)
class Protocol:
    name: str
    title: str
    model: object
    search: object
    step_km: float
    digits: int
    training_limit_km: float
    distance_errors_km: tuple
    timing_points: int

    @property
    def settings(self):
        return self.model.NAMES

    @property
    def low(self):
        return self.search.LOW

    @property
    def high(self):
        return self.search.HIGH

    def rates(self, settings, L, Y0, ed, N):
        return np.asarray(self.model.key_rate(settings, L, Y0, ed, N), float)

    def rate(self, settings, L, Y0, ed, N):
        return self.search.rate(settings, L, Y0, ed, N)


PROTOCOLS = {
    "bb84": Protocol("bb84", "BB84", keyrate_bb84, search_bb84, 5.0, 8, 135.0, (1.0, 2.5, 5.0), 600),
    "mdi": Protocol("mdi", "MDI-QKD", keyrate_mdi, search_mdi, 3.0, 12, 60.0, (0.5, 1.25, 2.5), 400),
}
