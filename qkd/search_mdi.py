import time

import numpy as np
from scipy.optimize import minimize

from qkd import keyrate_mdi as model

LOW = np.array([b[0] for b in model.BOUNDS], float)
HIGH = np.array([b[1] for b in model.BOUNDS], float)
NO_KEY = 40.0


def clip(settings):
    return np.minimum(np.maximum(np.asarray(settings, float), LOW), HIGH)


def rate(settings, L, Y0, ed, N):
    return float(model.key_rate(clip(settings), L, Y0, ed, N))


def objective(free, L, Y0, ed, N):
    r = float(model.key_rate(clip(model.from_free(free)), L, Y0, ed, N))
    return -np.log10(r) if r > 0.0 else NO_KEY


def simplex_around(free, size):
    return np.vstack([free] + [free + size * np.eye(len(free))[i] for i in range(len(free))])


def local_search(start, L, Y0, ed, N, *, first_size=0.10, next_size=0.04, rounds=3, max_evaluations=800):
    start = clip(start)
    if rate(start, L, Y0, ed, N) <= 0.0:
        return start, 0.0, 1
    free = model.to_free(start)
    evaluations, previous = 0, None
    for k in range(rounds):
        result = minimize(objective, free, args=(L, Y0, ed, N), method="Nelder-Mead",
                          options=dict(initial_simplex=simplex_around(free, first_size if k == 0 else next_size),
                                       xatol=1e-5, fatol=1e-8, maxfev=max_evaluations, adaptive=True))
        evaluations += result.nfev
        free = model.to_free(clip(model.from_free(result.x)))
        if previous is not None and previous - result.fun < 1e-7:
            break
        previous = result.fun
    settings = clip(model.from_free(free))
    return settings, rate(settings, L, Y0, ed, N), int(evaluations)


def short_search(start, L, Y0, ed, N, evaluations):
    return local_search(start, L, Y0, ed, N, max_evaluations=int(evaluations), rounds=1)


def random_settings(rng, n):
    def log_uniform(a, b):
        return np.exp(rng.uniform(np.log(a), np.log(b), n))

    s, nu = log_uniform(0.1, 0.9), log_uniform(0.01, 0.1)
    mu = nu + log_uniform(0.05, 0.4)
    p_mu, p_nu, p_s = log_uniform(0.003, 0.05), log_uniform(0.03, 0.3), rng.uniform(0.4, 0.9, n)
    total = p_s + p_mu + p_nu
    scale = np.where(total > 0.97, 0.97 / total, 1.0)
    return clip(np.column_stack([s, mu, nu, p_s * scale, p_mu * scale, p_nu * scale]))


def search_from_scratch(L, Y0, ed, N, *, seed=0, samples=20000, starts=5):
    rng = np.random.default_rng(seed)
    candidates = random_settings(rng, samples)
    rates = np.nan_to_num(np.asarray(model.key_rate(candidates, L, Y0, ed, N), float))
    best, best_rate, evaluations = None, 0.0, 0
    for i in np.argsort(rates)[::-1][:starts]:
        if rates[i] <= 0.0:
            break
        settings, r, n = local_search(candidates[i], L, Y0, ed, N, first_size=0.20)
        evaluations += n
        if r > best_rate:
            best, best_rate = settings, r
    return best, best_rate, evaluations


def search_nearby(settings, L, Y0, ed, N, *, seed=0, samples=1500):
    rng = np.random.default_rng(seed)
    free = model.to_free(clip(settings))
    evaluations = 0
    for spread in (0.05, 0.15, 0.4):
        evaluations += samples
        shifted = free + spread * rng.standard_normal((samples, 6))
        candidates = np.array([clip(model.from_free(v)) for v in shifted])
        rates = np.nan_to_num(np.asarray(model.key_rate(candidates, L, Y0, ed, N), float))
        i = int(np.argmax(rates))
        if rates[i] > 0.0:
            found, r, n = local_search(candidates[i], L, Y0, ed, N)
            return found, r, evaluations + n
    return None, 0.0, evaluations


def search_curve(Y0, ed, N, *, step=3.0, min_step=0.25, max_distance=400.0, seed=0):
    started = time.perf_counter()
    settings, r, n = search_from_scratch(0.0, Y0, ed, N, seed=seed)
    if settings is None or r <= 0.0:
        return [], float("nan")
    rows = [dict(L=0.0, R=r, x=settings, t=time.perf_counter() - started, nfev=n)]
    L, current, seconds, evaluations = 0.0, step, 0.0, 0
    while L < max_distance:
        started = time.perf_counter()
        candidate, r, n = local_search(settings, L + current, Y0, ed, N)
        evaluations += n
        if r <= 0.0:
            nearby, nearby_rate, n = search_nearby(settings, L + current, Y0, ed, N, seed=seed)
            evaluations += n
            if nearby is not None and nearby_rate > 0.0:
                candidate, r = nearby, nearby_rate
        seconds += time.perf_counter() - started
        if r <= 0.0:
            if current <= min_step:
                break
            current = max(current / 2.0, min_step)
            continue
        L, settings = L + current, candidate
        rows.append(dict(L=L, R=r, x=candidate, t=seconds, nfev=evaluations))
        current, seconds, evaluations = step, 0.0, 0
    return rows, L
