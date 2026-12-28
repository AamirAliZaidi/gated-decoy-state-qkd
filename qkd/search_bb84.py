import time

import numpy as np
from scipy.optimize import differential_evolution, minimize

from qkd import keyrate_bb84 as model

LOW = np.array([b[0] for b in model.BOUNDS], float)
HIGH = np.array([b[1] for b in model.BOUNDS], float)
SPAN = HIGH - LOW


def rate(settings, L, Y0, ed, N):
    return float(model.key_rate(np.clip(np.asarray(settings, float), LOW, HIGH), L, Y0, ed, N))


def local_search(start, L, Y0, ed, N, *, step=0.03, max_evaluations=1500):
    start = np.asarray(start, float)
    if rate(start, L, Y0, ed, N) <= 0.0:
        return start, 0.0, 1
    z0 = (start - LOW) / SPAN

    def objective(z):
        return -np.log10(rate(LOW + SPAN * np.clip(z, 0.0, 1.0), L, Y0, ed, N) + 1e-30)

    direction = np.where(z0 < 0.5, 1.0, -1.0)
    simplex = np.vstack([z0] + [z0 + step * direction[i] * np.eye(5)[i] for i in range(5)])
    result = minimize(objective, z0, method="Nelder-Mead",
                      options=dict(initial_simplex=simplex, xatol=1e-8, fatol=1e-10,
                                   maxfev=max_evaluations, adaptive=True))
    settings = LOW + SPAN * np.clip(result.x, 0.0, 1.0)
    return settings, rate(settings, L, Y0, ed, N), int(result.nfev)


def short_search(start, L, Y0, ed, N, evaluations):
    return local_search(start, L, Y0, ed, N, max_evaluations=int(evaluations))


def global_search(L, Y0, ed, N, *, start=None, seed=0, population=40, generations=600):
    def objective(x):
        return -np.log10(model.key_rate(x.T, L, Y0, ed, N) + 1e-30)

    result = differential_evolution(objective, model.BOUNDS, vectorized=True, updating="deferred", seed=seed,
                                    popsize=population, maxiter=generations, tol=1e-12, atol=0.0,
                                    polish=False, init="latinhypercube", x0=start)
    return np.asarray(result.x, float), float(model.key_rate(result.x, L, Y0, ed, N))


def search_from_scratch(L, Y0, ed, N, *, seed=0, samples=20000, starts=3):
    rng = np.random.default_rng(seed)
    candidates = LOW + SPAN * rng.random((samples, 5))
    rates = np.nan_to_num(np.asarray(model.key_rate(candidates, L, Y0, ed, N), float))
    best, best_rate, evaluations = None, 0.0, 0
    for i in np.argsort(rates)[::-1][:starts]:
        if rates[i] <= 0.0:
            break
        settings, r, n = local_search(candidates[i], L, Y0, ed, N)
        evaluations += n
        if r > best_rate:
            best, best_rate = settings, r
    return best, best_rate, evaluations


def search_curve(Y0, ed, N, *, step=5.0, min_step=0.25, max_distance=400.0):
    started = time.perf_counter()
    settings, r = global_search(0.0, Y0, ed, N)
    if r <= 0.0:
        return [], float("nan")
    rows = [dict(L=0.0, R=r, x=settings, t=time.perf_counter() - started, nfev=0)]
    L, current, seconds = 0.0, step, 0.0
    while L < max_distance:
        started = time.perf_counter()
        candidate, r, n = local_search(settings, L + current, Y0, ed, N)
        seconds += time.perf_counter() - started
        if r <= 0.0:
            if current <= min_step:
                break
            current = max(current / 2.0, min_step)
            continue
        L, settings = L + current, candidate
        rows.append(dict(L=L, R=r, x=candidate, t=seconds, nfev=n))
        current, seconds = step, 0.0
    return rows, L
