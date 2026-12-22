"""Orlando and Ricciardello, Eqs. (5)–(18). Time starts at each interval."""
import numpy as np


def advance(p_k, p_dot_k, p_ib, p_gb, c_c, c_s, r_1, r_2, mu_k, dt):
    """One row per particle. Each particle shares r_1 and r_2 across coordinates."""
    r_1, r_2 = r_1[:, None], r_2[:, None]
    # Eqs. (5) and (6). Keep the same random factors in the forcing.
    f_k = c_c * r_1 * p_ib + c_s * r_2 * p_gb
    omega_k_sq = c_c * r_1 + c_s * r_2
    omega_k = np.sqrt(omega_k_sq)
    active = omega_k != 0
    zeta_k = np.divide(1 - mu_k, 2 * omega_k, where=active, out=np.zeros_like(omega_k))
    particular = np.divide(f_k, omega_k_sq, where=active, out=np.zeros_like(p_k))

    # Eq. (13). A complex square root includes the conjugate pair.
    root = np.sqrt((zeta_k**2 - 1).astype(complex))
    lambda_1_k = -omega_k * (zeta_k + root)
    lambda_2_k = -omega_k * (zeta_k - root)
    # For zero attraction Eq. (5) gives roots -(1-mu_k), 0 directly.
    lambda_1_k[~active] = -(1 - mu_k)
    lambda_2_k[~active] = 0

    distinct = (lambda_1_k != lambda_2_k)[:, 0]
    p_next = np.empty_like(p_k)
    p_dot_next = np.empty_like(p_dot_k)
    if distinct.any():
        p_next[distinct], p_dot_next[distinct] = _distinct(
            p_k[distinct], p_dot_k[distinct], particular[distinct],
            lambda_1_k[distinct], lambda_2_k[distinct], dt)
    if (~distinct).any():
        p_next[~distinct], p_dot_next[~distinct] = _repeated(
            p_k[~distinct], p_dot_k[~distinct], particular[~distinct],
            lambda_1_k[~distinct].real, dt)
    return p_next, p_dot_next


def _distinct(p_k, p_dot_k, particular, lambda_1_k, lambda_2_k, dt):
    """Eqs. (14)–(15) and the time derivative of (14)."""
    # At local time zero both exponentials in the denominators of (15) are 1.
    c_1_k = ((p_k - particular) * lambda_2_k - p_dot_k) / (lambda_2_k - lambda_1_k)
    c_2_k = (p_dot_k - (p_k - particular) * lambda_1_k) / (lambda_2_k - lambda_1_k)
    exp_1 = np.exp(lambda_1_k * dt)
    exp_2 = np.exp(lambda_2_k * dt)
    p_next = c_1_k * exp_1 + c_2_k * exp_2 + particular
    p_dot_next = lambda_1_k * c_1_k * exp_1 + lambda_2_k * c_2_k * exp_2

    # Sum the SAME two terms without cancellation for nearly equal real roots.
    close = ((lambda_1_k.imag == 0) & (np.abs(lambda_2_k-lambda_1_k)*dt < 1e-4))[:, 0]
    if close.any():
        gap = (lambda_1_k[close] - lambda_2_k[close]).real
        correction = c_1_k[close] * np.expm1(gap * dt)
        p_next[close] = particular[close] + exp_2[close] * (
            p_k[close] - particular[close] + correction)
        p_dot_next[close] = exp_2[close] * (
            p_dot_k[close] + lambda_1_k[close] * correction)
    return p_next.real, p_dot_next.real


def _repeated(p_k, p_dot_k, particular, lambda_bar_k, dt):
    """Eqs. (16)–(18) with local origin and the time derivative of (16)."""
    c_1_k = p_k - particular
    c_2_k = p_dot_k - lambda_bar_k * (p_k - particular)
    exp_k = np.exp(lambda_bar_k * dt)
    p_next = (c_1_k + c_2_k * dt) * exp_k + particular
    p_dot_next = (c_2_k + lambda_bar_k * (c_1_k + c_2_k * dt)) * exp_k
    return p_next, p_dot_next
