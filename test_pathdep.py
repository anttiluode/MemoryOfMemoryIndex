"""Plumbing tests on a random tiny model.   python -m unittest test_pathdep"""
import tempfile
import unittest

import numpy as np

import lm as L
import measure as M
import pathdep
from space import Space


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lm = L.tiny()
        cls.sp = Space(cls.lm, limit=200)

    def test_frame_slots_hold_the_neutral_token(self):
        ids, pos = self.lm.frame(5, "about")
        self.assertEqual([ids[p] for p in pos], [self.lm.neutral_id] * 5)
        self.assertEqual(pos, list(range(pos[0], pos[0] + 5)))

    def test_same_walk_same_answer_any_batch(self):
        V = self.sp.raw(self.sp.spots([[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 3, 4]]))
        a, b = self.lm.run(V, "end", batch=64), self.lm.run(V, "end", batch=1)
        self.assertLess(M.js(self.lm, a["ans"], b["ans"]).max(), 1e-6)
        self.assertLess(M.js(self.lm, a["ans"][:1], a["ans"][2:3]).max(), 1e-6)

    def test_earlier_slot_can_change_the_answer(self):
        V = self.sp.raw(self.sp.spots([[1, 2, 3, 4], [9, 2, 3, 4]]))
        o = self.lm.run(V, "about")
        self.assertGreater(M.js(self.lm, o["ans"][:1], o["ans"][1:])[0], 0)
        self.assertGreater(M.cosd(o[self.lm.later[-1]][0], o[self.lm.later[-1]][1]), 0)

    def test_into_ends_where_asked(self):
        c = self.sp.into(np.random.default_rng(0), 17, 6)
        self.assertEqual(len(c), 6)
        self.assertEqual(c[-1], 17)
        self.assertEqual(len(set(c)), 6)

    def test_js_is_zero_for_same_and_bounded(self):
        H = np.random.default_rng(0).standard_normal((3, self.lm.d)).astype(np.float32)
        self.assertLess(M.js(self.lm, H, H).max(), 1e-6)
        self.assertLessEqual(M.js(self.lm, H, H[::-1].copy()).max(), np.log(2) + 1e-5)

    def test_ridge_recovers_a_linear_map(self):
        rng = np.random.default_rng(0)
        X, W = rng.standard_normal((300, 20)), rng.standard_normal((20, 5))
        P, _ = M.ridge(X[:250], X[:250] @ W, X[250:])
        self.assertGreater(M.r2(X[250:] @ W, P, (X[:250] @ W).mean(0)), 0.99)

    def test_whole_run(self):
        with tempfile.TemporaryDirectory() as d:
            pathdep.main(["--tiny", "--out", d, "--k", "4"])


if __name__ == "__main__":
    unittest.main()
