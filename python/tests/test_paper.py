"""Check the article's absolute-time expressions against the local-time code."""
import cmath
import unittest

import numpy as np

from cpso._step import advance


def absolute_time(p_k, p_dot_k, p_ib, p_gb, c_c, c_s, r_1, r_2, mu_k, dt, k):
    """Eqs. (13)–(18) at finite k*dt. Return both ends of a single interval."""
    t_k = k * dt
    f_k = c_c * r_1 * p_ib + c_s * r_2 * p_gb
    omega_k_sq = c_c * r_1 + c_s * r_2
    omega_k = omega_k_sq**0.5
    zeta_k = (1 - mu_k) / (2 * omega_k)
    lambda_1_k = -omega_k * (zeta_k + cmath.sqrt(zeta_k**2 - 1))
    lambda_2_k = -omega_k * (zeta_k - cmath.sqrt(zeta_k**2 - 1))
    particular = f_k / omega_k_sq

    if lambda_1_k != lambda_2_k:
        # Eq. (15) including both denominators at k*dt.
        c_1_k = ((p_k-particular)*lambda_2_k - p_dot_k) / (
            (lambda_2_k-lambda_1_k)*cmath.exp(lambda_1_k*t_k))
        c_2_k = (p_dot_k - (p_k-particular)*lambda_1_k) / (
            (lambda_2_k-lambda_1_k)*cmath.exp(lambda_2_k*t_k))

        def state(t):
            first = c_1_k * cmath.exp(lambda_1_k*t)
            second = c_2_k * cmath.exp(lambda_2_k*t)
            return first+second+particular, lambda_1_k*first+lambda_2_k*second
    else:
        lambda_bar_k = lambda_1_k
        # Eq. (17). Eq. (18) gives the coefficient at the local origin.
        c_1_k = ((p_k-particular)*(1+lambda_bar_k*t_k) - p_dot_k*t_k) * cmath.exp(
            -lambda_bar_k*t_k)
        c_2_local = p_dot_k - lambda_bar_k*(p_k-particular)
        # Conversion to absolute time is required by the two conditions of (9).
        c_2_k = c_2_local * cmath.exp(-lambda_bar_k*t_k)

        def state(t):
            exponential = cmath.exp(lambda_bar_k*t)
            value = (c_1_k+c_2_k*t)*exponential
            return value+particular, c_2_k*exponential+lambda_bar_k*value
    return state(t_k), state(t_k+dt)


class PaperTests(unittest.TestCase):
    def test_equations_at_nonzero_time(self):
        for r_1, r_2 in [(.75, .5), (.01, .02), (.03125, .03125)]:
            for k in (0, 3, 11):
                with self.subTest(r_1=r_1, r_2=r_2, k=k):
                    args = (-1., 2., 4., .25, 1., 1., r_1, r_2, .5, .75)
                    initial, final = absolute_time(*args, k)
                    np.testing.assert_allclose(initial, args[:2], atol=2e-13, rtol=2e-13)
                    actual = advance(*(np.array([[v]]) for v in args[:4]),
                                     1., 1., np.array([r_1]), np.array([r_2]), .5, .75)
                    np.testing.assert_allclose(np.ravel(actual), final, atol=2e-13, rtol=2e-13)

    def test_mixed_roots_in_one_swarm(self):
        p_k = np.array([[-1., 3.], [2., 0.], [3., 1.], [5., 7.]])
        p_dot_k = np.full_like(p_k, .4)
        p_ib = p_k + 2.
        p_gb = np.array([.25, 1.5])
        r_1 = np.array([.75, .01, .03125, 0.])
        r_2 = np.array([.50, .02, .03125, 0.])
        p_next, p_dot_next = advance(p_k,p_dot_k,p_ib,p_gb,1.,1.,r_1,r_2,.5,.75)
        for i in range(3):
            for j in range(2):
                _, final = absolute_time(p_k[i,j],p_dot_k[i,j],p_ib[i,j],p_gb[j],
                                         1.,1.,r_1[i],r_2[i],.5,.75,3)
                np.testing.assert_allclose([p_next[i,j],p_dot_next[i,j]], final, atol=2e-13, rtol=2e-13)
        np.testing.assert_allclose(p_next[3], p_k[3] + .8*(1-np.exp(-.375)))
        np.testing.assert_allclose(p_dot_next[3], .4*np.exp(-.375))
