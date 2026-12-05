"""Privacy amplification with Toeplitz universal hashing, and the finite-key length.

Toeplitz matrices form a 2-universal family; by the Leftover Hash Lemma (Bennett,
Brassard, Crépeau & Maurer 1995; Renner 2005) hashing an n-bit string with smooth
min-entropy H_min^eps onto ℓ bits is eps_PA-secure when

    ℓ ≤ H_min^eps − 2 log2(1 / eps_PA).

Key length (decoy-state BB84, prototype finite-key form, structure after Lim, Curty,
Walenta, Xu & Zbinden, PRA 89, 022307 (2014)):

    ℓ = n1_L (1 − H2(e1_U)) − leak_EC − log2(2/eps_cor) − 2 log2(1/eps_PA)

where n1_L is a lower bound on the number of sifted signal bits that came from
single-photon pulses and e1_U an upper bound on their (phase) error rate, both from
Hoeffding-corrected decoy statistics.  **Simplification (documented limitation):** the
phase-error rate is taken equal to the single-photon bit-error bound; the additional
statistical fluctuation between bit and phase error (Fung, Ma & Chau 2010) is not
included in this prototype.
"""
from __future__ import annotations

from math import floor, log2

import numpy as np
from scipy.signal import fftconvolve


def toeplitz_hash(bits: np.ndarray, seed: np.ndarray, out_len: int) -> np.ndarray:
    """y = T x (mod 2) with T the (out_len × n) Toeplitz matrix defined by ``seed``
    (length n + out_len − 1).  Computed with an FFT convolution in O(n log n)."""
    x = np.asarray(bits, dtype=np.float64)
    s = np.asarray(seed, dtype=np.float64)
    n = x.size
    assert s.size == n + out_len - 1, "seed must have n + out_len - 1 bits"
    if n == 0 or out_len == 0:
        return np.zeros(out_len, dtype=np.uint8)
    y = fftconvolve(s, x, mode="valid")          # y[i] = Σ_j s[n-1+i-j] x[j]
    return (np.rint(y).astype(np.int64) & 1).astype(np.uint8)


def toeplitz_hash_exact(bits, seed, out_len):
    """Reference O(n·ℓ) implementation (used in the tests)."""
    x = np.asarray(bits, dtype=np.int64)
    s = np.asarray(seed, dtype=np.int64)
    n = x.size
    out = np.zeros(out_len, dtype=np.uint8)
    for i in range(out_len):
        row = s[n - 1 + i - np.arange(n)]
        out[i] = int(row @ x) & 1
    return out


def h2(p: float) -> float:
    p = min(max(p, 1e-15), 1 - 1e-15)
    return -(p * log2(p) + (1 - p) * log2(1 - p))


def final_key_length(n_sifted: int, q_mu: float, q1_L: float, e1_U: float,
                     leak_ec: int, eps_cor: float = 1e-15, eps_pa: float = 1e-10) -> int:
    """Secure key length ℓ (bits) from the sifted signal bits of one session."""
    n1_L = n_sifted * q1_L / max(q_mu, 1e-12)
    ell = n1_L * (1 - h2(e1_U)) - leak_ec - log2(2 / eps_cor) - 2 * log2(1 / eps_pa)
    return max(int(floor(ell)), 0)


def privacy_amplify(reconciled: np.ndarray, ell: int, rng: np.random.Generator):
    """Return (final_key, public_seed)."""
    n = reconciled.size
    seed = rng.integers(0, 2, n + ell - 1).astype(np.uint8)
    return toeplitz_hash(reconciled, seed, ell), seed
