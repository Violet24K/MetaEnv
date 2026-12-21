"""Checks of the bootstrap code. Run with: python -m unittest discover tests"""

import random
import unittest

from metaenv import stats


class Bootstrap(unittest.TestCase):
    def test_mean_matches_reference(self):
        # the reference implementation the paper's intervals were computed with
        def boot(v, n=10000, seed=0):
            rnd, k = random.Random(seed), len(v)
            m = sorted(sum(rnd.choice(v) for _ in range(k)) / k for _ in range(n))
            return sum(v) / k, m[int(.025 * n)], m[int(.975 * n)]
        v = [random.Random(1).random() for _ in range(40)]
        self.assertEqual(stats.bootstrap_mean(v), boot(v))

    def test_cluster_reduces_to_mean_for_singletons(self):
        v = [float(i % 3 == 0) for i in range(30)]
        self.assertEqual(stats.bootstrap_cluster({i: [x] for i, x in enumerate(v)}), stats.bootstrap_mean(v))

    def test_cluster_point_estimate_is_task_mean(self):
        m, lo, hi = stats.bootstrap_cluster({"a": [1, 1, 1, 0], "b": [0]})
        self.assertAlmostEqual(m, 3 / 5)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)

    def test_per_task_mean(self):
        rows = [{"t": 1, "s": 1}, {"t": 1, "s": 0}, {"t": 2, "s": 1}]
        self.assertEqual(stats.per_task_mean(rows, lambda r: r["t"], lambda r: r["s"]), {1: 0.5, 2: 1.0})


if __name__ == "__main__":
    unittest.main()
