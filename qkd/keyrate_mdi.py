import numpy as np
from scipy.special import erfcinv, i0

NAMES = ["s", "mu", "nu", "Ps", "Pmu", "Pnu"]
BOUNDS = [(0.02, 1.5), (0.02, 1.0), (1e-4, 0.5), (0.05, 0.995), (1e-4, 0.5), (1e-3, 0.8)]


def standard_deviations(eps):
    return float(np.sqrt(2.0) * erfcinv(eps))


def h2(x):
    x = np.clip(x, 1e-300, 1.0 - 1e-16)
    return -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x)


def bell_state_probabilities(a_h, a_v, b_h, b_v, Y0):
    u_h = (1.0 - Y0) * np.exp(-(a_h ** 2 + b_h ** 2) / 2.0)
    u_v = (1.0 - Y0) * np.exp(-(a_v ** 2 + b_v ** 2) / 2.0)
    beat_h, beat_v = a_h * b_h, a_v * b_v
    cross = u_h * u_v
    triplet = 2.0 * cross * (i0(beat_h + beat_v) - u_h * i0(beat_v) - u_v * i0(beat_h) + cross)
    singlet = 2.0 * cross * (i0(beat_v - beat_h) - u_h * i0(beat_v) - u_v * i0(beat_h) + cross)
    return triplet, singlet


def gain_and_error_gain(amplitude_a, amplitude_b, basis, theta, Y0):
    if basis == "Z":
        c, s = np.cos(theta), np.sin(theta)
        first, second = (c, s), (-s, c)
    else:
        angle = np.pi / 4.0 + theta
        first = (np.cos(angle), np.sin(angle))
        second = (-np.sin(angle), np.cos(angle))
    same_triplet, same_singlet = bell_state_probabilities(
        amplitude_a * first[0], amplitude_a * first[1], amplitude_b * first[0], amplitude_b * first[1], Y0)
    other_triplet, other_singlet = bell_state_probabilities(
        amplitude_a * first[0], amplitude_a * first[1], amplitude_b * second[0], amplitude_b * second[1], Y0)
    gain = 0.5 * ((same_triplet + same_singlet) + (other_triplet + other_singlet))
    if basis == "Z":
        error_gain = 0.5 * (same_triplet + same_singlet)
    else:
        error_gain = 0.5 * (same_singlet + other_triplet)
    return gain, error_gain


def key_rate(settings, L_km, Y0, ed, N, *, alpha_db_km=0.2, eta_d=0.8, f_ec=1.16, eps=1e-7,
             vacuum_error="half_gain"):
    x = np.asarray(settings, float)
    s, mu, nu, p_s, p_mu, p_nu = [x[..., i] for i in range(6)]
    p_0 = 1.0 - p_s - p_mu - p_nu
    gamma = standard_deviations(eps)
    eta = eta_d * 10.0 ** (-alpha_db_km * L_km / 10.0)
    theta = np.arcsin(np.sqrt(ed / 2.0))

    def amplitude(intensity):
        return np.sqrt(np.maximum(intensity, 0.0) * eta)

    zero = np.zeros_like(s)
    q_ss, t_ss = gain_and_error_gain(amplitude(s), amplitude(s), "Z", theta, Y0)
    q_nn, t_nn = gain_and_error_gain(amplitude(nu), amplitude(nu), "X", theta, Y0)
    q_n0, t_n0 = gain_and_error_gain(amplitude(nu), amplitude(zero), "X", theta, Y0)
    q_mm, _ = gain_and_error_gain(amplitude(mu), amplitude(mu), "X", theta, Y0)
    q_m0, _ = gain_and_error_gain(amplitude(mu), amplitude(zero), "X", theta, Y0)
    q_00, t_00 = gain_and_error_gain(amplitude(zero), amplitude(zero), "X", theta, Y0)

    with np.errstate(all="ignore"):
        def lower(value, pulses):
            return np.maximum(value - gamma * np.sqrt(value / pulses), 0.0)

        def upper(value, pulses):
            return value + gamma * np.sqrt(value / pulses)

        n_nn, n_n0, n_mm, n_m0, n_00 = N * p_nu * p_nu, N * p_nu * p_0, N * p_mu * p_mu, N * p_mu * p_0, N * p_0 * p_0
        weak = np.exp(2 * nu) * lower(q_nn, n_nn) - 2 * np.exp(nu) * upper(q_n0, n_n0) + lower(q_00, n_00)
        strong = np.exp(2 * mu) * upper(q_mm, n_mm) - 2 * np.exp(mu) * lower(q_m0, n_m0) + lower(q_00, n_00)
        single_yield = (mu / nu ** 2 * weak - nu / mu ** 2 * strong) / (mu - nu)
        if vacuum_error == "half_gain":
            t_n0_lower, t_00_upper = 0.5 * lower(q_n0, n_n0), 0.5 * upper(q_00, n_00)
        else:
            t_n0_lower, t_00_upper = lower(t_n0, n_n0), upper(t_00, n_00)
        error_term = np.exp(2 * nu) * upper(t_nn, n_nn) - 2 * np.exp(nu) * t_n0_lower + t_00_upper
        phase_error = np.minimum(error_term / (nu ** 2 * single_yield), 0.5)
        rate = p_s ** 2 * (s ** 2 * np.exp(-2 * s) * single_yield * (1.0 - h2(phase_error)) - f_ec * q_ss * h2(t_ss / q_ss))
        valid = (p_0 > 0) & (mu > nu) & (nu > 0) & (s > 0) & (single_yield > 0) & np.isfinite(rate)
        rate = np.maximum(np.where(valid, rate, 0.0), 0.0)
    return rate if np.ndim(rate) else float(rate)


def to_free(settings):
    s, mu, nu, p_s, p_mu, p_nu = [float(v) for v in settings]
    p_0 = 1.0 - p_s - p_mu - p_nu
    return np.array([np.log(s), np.log(nu), np.log(mu - nu), np.log(p_s / p_0), np.log(p_mu / p_0), np.log(p_nu / p_0)])


def from_free(free):
    free = np.asarray(free, float)
    s, nu = np.exp(free[0]), np.exp(free[1])
    mu = nu + np.exp(free[2])
    logits = np.array([free[3], free[4], free[5], 0.0])
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    return np.array([s, mu, nu, weights[0], weights[1], weights[2]])
