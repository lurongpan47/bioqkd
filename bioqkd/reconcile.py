"""Cascade information reconciliation (Brassard & Salvail, EUROCRYPT 1993).

Bob corrects his sifted string towards Alice's using interactive parity exchanges.
Every parity disclosed over the public channel is counted in ``leaked`` so that the
privacy-amplification step can subtract it.

Implementation notes
--------------------
* pass *i* uses block size k_i = 2^(i-1) k_1 with k_1 ≈ 0.73 / QBER (Brassard–Salvail)
* an odd block is corrected with BINARY (log2 k parity queries)
* a corrected bit flips the parity of every block in earlier passes that contains it;
  these blocks are pushed on a work queue (the "cascade")
* the function is deterministic given ``seed`` (the permutations are public)
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2
from typing import Optional

import numpy as np


@dataclass
class CascadeResult:
    corrected: np.ndarray
    leaked: int
    residual_errors: int
    passes: int
    efficiency: float      # leaked / (n * H2(qber))


def _h2(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -(p * log2(p) + (1 - p) * log2(1 - p))


def cascade(alice: np.ndarray, bob: np.ndarray, qber: float, n_passes: int = 4,
            seed: int = 0, k1: Optional[int] = None) -> CascadeResult:
    alice = np.asarray(alice, dtype=np.uint8)
    bob = np.asarray(bob, dtype=np.uint8).copy()
    n = alice.size
    rng = np.random.default_rng(seed)
    qber = max(qber, 1e-4)
    if k1 is None:
        k1 = int(min(max(ceil(0.73 / qber), 2), max(n // 2, 2)))
    leaked = 0
    perms, invs, ks = [], [], []
    # parity bookkeeping: odd[pass][block] = True if block currently has odd parity diff
    odd = []

    def block_of(p, pos):
        return invs[p][pos] // ks[p]

    def block_idx(p, b):
        return perms[p][b * ks[p]:(b + 1) * ks[p]]

    def parity_diff(idx):
        nonlocal leaked
        leaked += 1
        return int(alice[idx].sum() & 1) ^ int(bob[idx].sum() & 1)

    def binary(idx):
        """Find and flip one erroneous bit in an odd block; returns its position."""
        idx = np.asarray(idx)
        while idx.size > 1:
            half = idx[: idx.size // 2]
            if parity_diff(half):
                idx = half
            else:
                idx = idx[idx.size // 2:]
        pos = int(idx[0])
        bob[pos] ^= 1
        return pos

    for p in range(n_passes):
        k = min(k1 * (2 ** p), n)
        perm = np.arange(n) if p == 0 else rng.permutation(n)
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n)
        perms.append(perm); invs.append(inv); ks.append(k)
        nb = ceil(n / k)
        odd.append([False] * nb)
        queue = []
        for b in range(nb):
            if parity_diff(block_idx(p, b)):
                odd[p][b] = True
                queue.append((p, b))
        # cascade: process every odd block (this and earlier passes) until none remain
        while queue:
            pp, bb = queue.pop()
            if not odd[pp][bb]:
                continue
            pos = binary(block_idx(pp, bb))
            # flipping `pos` toggles the parity of its block in every pass so far
            for q in range(p + 1):
                bq = block_of(q, pos)
                odd[q][bq] = not odd[q][bq]
                if odd[q][bq]:
                    queue.append((q, bq))
    residual = int((alice != bob).sum())
    eff = leaked / max(n * _h2(qber), 1e-9)
    return CascadeResult(corrected=bob, leaked=leaked, residual_errors=residual,
                         passes=n_passes, efficiency=float(eff))
