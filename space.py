"""The landscape and the walks through it.

Space is LooseQualia's: every word's block-8 state, centred by the mean of all words. A spot is any direction in
it; written into Qwen it becomes  mu + m * p / |p|  (m: the median word length), exactly as LooseQualia writes it.

Walks are chains of neighbouring words, the way the explorer drifts: each next word is drawn from the K nearest
of the one before. A "continuous" walk stands somewhere on the straight line between two neighbours instead of on a
word, like LooseQualia's in-between pictures, so its decoded label (the nearest word) is not the whole vector.
"""
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


class Space:
    def __init__(self, lm, words_file=os.path.join(HERE, "data", "words.json"), limit=None, cache_dir=None):
        with open(words_file, encoding="utf-8") as f:
            words = json.load(f)["w"]
        self.words = words[:limit] if limit else words
        self.index = {w: i for i, w in enumerate(self.words)}
        self.lm = lm
        R = self._read(cache_dir)
        self.mu = R.mean(0)
        self.C = R - self.mu
        self.m = float(np.median(np.linalg.norm(self.C, axis=1)))
        self.U = unit(self.C)
        blank = lm.states([lm.neutral.strip()])[0] - self.mu     # the neutral slot word's own state
        self.blank = blank

    def _read(self, cache_dir):
        cfg = self.lm.model.config
        key = hashlib.md5((str(getattr(cfg, "_name_or_path", "tiny")) + str(cfg.hidden_size) + str(self.lm.read)
                           + str(self.lm.dtype) + "|".join(self.words)).encode()).hexdigest()[:10]
        path = os.path.join(cache_dir, f"states_{key}.npy") if cache_dir else None
        if path and os.path.exists(path):
            return np.load(path)
        print(f"Qwen reads {len(self.words)} words (cached after the first time)...", flush=True)
        R = self.lm.states(self.words)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.save(path, R)
        return R

    # ------------------------------------------------------------------ spots
    def raw(self, P):
        """Centred spots [..., d] -> raw vectors to write into Qwen (word mean + direction at word length)."""
        return self.mu + self.m * unit(P)

    def nearest(self, P, k=1):
        """Indices of the k nearest words (cosine) for each spot. [n, k]"""
        cos = unit(P) @ self.U.T
        ix = np.argpartition(-cos, min(k, cos.shape[1] - 1), axis=1)[:, :k]
        order = np.take_along_axis(-cos, ix, 1).argsort(1)
        return np.take_along_axis(ix, order, 1)

    def neighbours(self, i, K):
        cos = self.U @ self.U[i]
        cos[i] = -np.inf
        return np.argpartition(-cos, K)[:K]

    # ------------------------------------------------------------------ walks
    def chain(self, rng, start, length, K=40):
        """`length` words, starting at `start`, each drawn from the K nearest of the one before, no repeats."""
        out = [int(start)]
        while len(out) < length:
            nb = [j for j in self.neighbours(out[-1], K) if j not in out]
            out.append(int(rng.choice(nb)) if nb else int(rng.integers(len(self.words))))
        return out

    def into(self, rng, end, length, K=40):
        """A chain of `length` words that ENDS at `end`: walked backwards from it, then reversed."""
        return self.chain(rng, end, length, K)[::-1]

    def spots(self, idx):
        """Word indices [..., k] -> centred spots [..., k, d]."""
        return self.C[np.asarray(idx)]

    def continuous(self, rng, length, K=40):
        """A walk that stands between words: slot j is on the line from word j to word j+1 of a chain."""
        ch = self.chain(rng, rng.integers(len(self.words)), length + 1, K)
        t = rng.uniform(0.15, 0.85, size=(length, 1)).astype(np.float32)
        P = (1 - t) * self.C[ch[:-1]] + t * self.C[ch[1:]]
        return P, ch

    def far(self, rng, i, share=0.2):
        """A word from the far `share` of the space, seen from word i."""
        cos = self.U @ self.U[i]
        pool = np.argsort(cos)[:max(int(share * len(cos)), 1)]
        return int(rng.choice(pool))
