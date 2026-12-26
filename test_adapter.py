import unittest
import numpy as np
from adapter import frozen_weights, objective, train, TARGET


class Training(unittest.TestCase):
    def test_freeze(self):
        w = frozen_weights()
        original = w.copy()
        a, b = train(w)
        np.testing.assert_array_equal(original, w)
        self.assertLess(objective(w + a @ b, TARGET)[0], objective(w, TARGET)[0])
        self.assertLessEqual(np.linalg.matrix_rank(a @ b), 2)

    def test_gradient(self):
        w = frozen_weights()
        _, grad = objective(w, TARGET)
        eps = 1e-5
        direction = np.random.default_rng(7).normal(size=w.shape)
        numerical = (objective(w + eps*direction, TARGET)[0] -
                     objective(w - eps*direction, TARGET)[0]) / (2*eps)
        self.assertAlmostEqual(numerical, float((direction*grad).sum()), places=6)

    def test_zero_rank(self):
        with self.assertRaises(ValueError):
            train(frozen_weights(), 0)
