"""Run from an installed distribution with unittest discovery."""
import unittest
from pathlib import Path

import numpy as np

from cpso import minimize
from cpso._step import advance

DATA = Path(__file__).resolve().parents[2] / "tests/reference"


def load(name):
    return np.loadtxt(DATA / (name + ".csv"), delimiter=",", skiprows=1)


def close(x, expected):
    np.testing.assert_allclose(x, expected, rtol=2e-11, atol=2e-12)


class NumericalTests(unittest.TestCase):
    def test_exact_step(self):
        for x, v, p, g, a, b, mu, h, xn, vn in load("steps"):
            with self.subTest(a=a, b=b, mu=mu, dt=h):
                inputs = (np.array([[t]]) for t in (x, v, p, g))
                result = advance(*inputs, a, b, np.ones(1), np.ones(1), mu, h)
                close(np.array(result).ravel(), [xn, vn])

    def test_composition(self):
        x, v = np.array([[1., 3.]]), np.array([[-.7, .2]])
        args = (x, np.array([-1., 8.]), 1., 1., np.array([.3]), np.array([.9]), .5)
        first = advance(x, v, *args, 1.2)
        close(advance(*first, *args, 1.2), advance(x, v, *args, 2.4))

    def test_trajectory(self):
        expected = load("trajectory")
        seen = []

        def loss(x):
            seen.append(x.copy())
            return np.sum((x - [1.25, 4.5])**2)

        result = minimize(loss, [(-3, 4), (1, 7)], particles=5, max_iters=6)
        close(seen, expected[:, 2:4])
        close(result.history, expected[::5, 6])
        close(result.x, expected[-1, 4:6])
        close(result.fun, expected[-1, 6])
        self.assertEqual((result.nit, result.nfev, result.seed), (6, 35, 42))

    def test_modified_rastrigin(self):
        def fn(x):
            z = x - np.pi
            return np.sum(z*z + 500 * (1 - np.cos(2 * (2 / 25) * np.pi * z)), axis=1)
        r = minimize(fn, [(-100, 100)]*2, vectorized=True, max_iters=50)
        self.assertLess(np.max(np.abs(r.x - np.pi)), 1e-6)
        self.assertEqual(r.nfev, 5100)
        self.assertTrue(np.all(np.diff(r.history) <= 0))
        self.assertEqual(r.fun, r.history[-1])


class InterfaceTests(unittest.TestCase):
    def test_scalar_batch_and_rng(self):
        def batch(x):
            return np.sum(x**2, axis=-1)
        state = np.random.get_state()
        options = dict(particles=11, max_iters=8, seed=0)
        first = minimize(batch, [(-1, 3)]*3, **options)
        second = minimize(batch, [(-1, 3)]*3, vectorized=True, **options)
        close(first.history, second.history)
        close(first.x, second.x)
        now = np.random.get_state()
        np.testing.assert_array_equal(state[1], now[1])
        self.assertEqual(state[2:], now[2:])

    def test_ties_and_budget(self):
        for steps in (0, 1, 3):
            seen = []
            def constant(x):
                seen.append(x.copy())
                x[0] = 100
                return 1
            r = minimize(constant, [(1, 2)], max_iters=steps, particles=1,
                         seed=0, c_c=0, c_s=0, mu_min=1, mu_max=1)
            close(r.x, seen[0])
            self.assertEqual(len(seen), r.nfev)
            self.assertEqual(len(r.history), steps + 1)
            self.assertTrue(np.all((np.array(seen)>=1) & (np.array(seen)<=2)))

    def test_invalid_inputs(self):
        for box in ([], [1,2], [(1,1)], [(1,-2)], [(0,np.inf)], [(0,1j)]):
            with self.assertRaises(ValueError):
                minimize(sum, box)
        for opts in (dict(particles=0), dict(dt=0), dict(c_s=-1), dict(mu_min=.95),
                     dict(seed=-1), dict(seed=2**32), dict(max_iters=True),
                     dict(max_iters=1.5), dict(mu_max=np.nan), dict(dt=np.inf)):
            with self.assertRaises(ValueError):
                minimize(sum, [(0,1)], **opts)
        for value in (np.nan, np.inf, [1.], 2j, "oops"):
            with self.assertRaises(ValueError):
                minimize(lambda x: value, [(0,1)])
        with self.assertRaises(ValueError):
            minimize(lambda x: 1., [(0,1)], vectorized=True)
        with self.assertRaises(TypeError):
            minimize(sum, [(0,1)], unknown=True)

    def test_callback_error(self):
        def invalid(x):
            raise RuntimeError("model failed")
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            minimize(invalid, [(0,1)])
