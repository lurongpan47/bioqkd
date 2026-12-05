"""Radical-pair spin dynamics as a quantum-biological entropy source.

Background
----------
The radical-pair mechanism (Schulten et al. 1978; Ritz, Adem & Schulten 2000; review:
Hore & Mouritsen, Annu. Rev. Biophys. 45, 299 (2016)) is the leading hypothesis for
avian magnetoreception: a photo-induced electron transfer in cryptochrome creates a
spin-correlated pair of radicals whose singlet/triplet character oscillates under the
combined action of the geomagnetic Zeeman interaction and anisotropic hyperfine
couplings.  The pair recombines from the singlet or the triplet manifold with
different chemical products, so the *product* of a single radical pair is the outcome
of a genuine quantum measurement on a coherently evolving spin system.

Model
-----
Two electron spins (A, B) and one spin-1/2 nucleus on each radical:

    H = omega (S_Az + S_Bz) + a_A S_A . I_A + a_B S_B . I_B

with omega = gamma_e B (electron Larmor frequency) and isotropic hyperfine couplings.
The pair is born in the singlet state with the nuclei in a maximally mixed state,
and recombines (Haberkorn 1976) with rate k from both manifolds.  The singlet yield

    Phi_S(B) = k * int_0^inf exp(-k t) P_S(t) dt,   P_S(t) = Tr[ P_S rho(t) ]

is a smooth function of the field.  A radical pair is therefore a tunable quantum coin:
the operating field B* with Phi_S(B*) = 1/2 gives one bit of min-entropy per pair.

What is simulated here is the *statistics* of that coin: the closed-form spin dynamics
are integrated exactly (eigen-decomposition of H), and bits are drawn as Bernoulli
outcomes with the computed Phi_S.  This is an honest emulation of the measurement
statistics, **not** a device-independent entropy certificate; a physical implementation
would require the usual loophole analysis of a quantum RNG (Herrero-Collantes & Garcia-
Escartin, Rev. Mod. Phys. 89, 015004 (2017)).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# Pauli / spin-1/2 operators
_sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
_sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex)
_sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
_I2 = np.eye(2, dtype=complex)

GAMMA_E = 1.760859e11          # rad s^-1 T^-1  (electron gyromagnetic ratio)
MHZ = 2 * np.pi * 1e6


def _kron(*ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


@dataclass
class RadicalPairModel:
    """Two radicals, one spin-1/2 nucleus each.  Hilbert-space dimension 16."""
    a_A: float = 1.0 * MHZ       # hyperfine coupling on radical A (rad/s)
    a_B: float = 0.5 * MHZ       # hyperfine coupling on radical B
    k: float = 1.0e6             # recombination rate (s^-1)

    def __post_init__(self):
        # ordering: electron A, electron B, nucleus A, nucleus B
        self.SA = [_kron(s, _I2, _I2, _I2) for s in (_sx, _sy, _sz)]
        self.SB = [_kron(_I2, s, _I2, _I2) for s in (_sx, _sy, _sz)]
        self.IA = [_kron(_I2, _I2, s, _I2) for s in (_sx, _sy, _sz)]
        self.IB = [_kron(_I2, _I2, _I2, s) for s in (_sx, _sy, _sz)]
        # singlet projector on the electron pair: P_S = 1/4 - S_A . S_B
        self.PS = 0.25 * np.eye(16, dtype=complex) - sum(a @ b for a, b in zip(self.SA, self.SB))
        self.H0 = sum(self.a_A * a @ i for a, i in zip(self.SA, self.IA)) + \
                  sum(self.a_B * b @ i for b, i in zip(self.SB, self.IB))
        self.Hz = self.SA[2] + self.SB[2]
        self.rho0 = self.PS / np.trace(self.PS).real      # singlet-born, nuclei mixed

    def hamiltonian(self, B_tesla: float) -> np.ndarray:
        return self.H0 + GAMMA_E * B_tesla * self.Hz

    def singlet_probability(self, B_tesla: float, t: np.ndarray) -> np.ndarray:
        """P_S(t) = Tr[P_S e^{-iHt} rho0 e^{iHt}] evaluated exactly."""
        w, V = np.linalg.eigh(self.hamiltonian(B_tesla))
        rho = V.conj().T @ self.rho0 @ V
        PS = V.conj().T @ self.PS @ V
        # P_S(t) = sum_{mn} PS_mn rho_nm e^{-i (w_n - w_m) t}
        M = PS.T * rho                                   # M[n, m] = PS_mn * rho_nm
        dw = w[:, None] - w[None, :]                     # dw[n, m] = w_n - w_m
        phases = np.exp(-1j * np.outer(t, dw.ravel()))
        return (phases @ M.ravel()).real

    def singlet_yield(self, B_tesla: float, n_t: int = 4000) -> float:
        """Phi_S = k ∫ e^{-kt} P_S(t) dt  (exact from the eigen-decomposition)."""
        w, V = np.linalg.eigh(self.hamiltonian(B_tesla))
        rho = V.conj().T @ self.rho0 @ V
        PS = V.conj().T @ self.PS @ V
        dw = w[:, None] - w[None, :]                     # dw[n, m] = w_n - w_m
        # ∫_0^∞ k e^{-kt} e^{-i dw t} dt = k / (k + i dw)
        kernel = self.k / (self.k + 1j * dw)
        return float(np.sum(PS.T * rho * kernel).real)

    def yield_curve(self, B_range: np.ndarray) -> np.ndarray:
        return np.array([self.singlet_yield(B) for B in B_range])

    def operating_field(self, B_lo: float = 0.0, B_hi: float = 5e-3, target: float = 0.5,
                        n_grid: int = 400) -> Tuple[float, float]:
        """Field in [B_lo, B_hi] whose singlet yield is closest to ``target``."""
        Bs = np.linspace(B_lo, B_hi, n_grid)
        ys = self.yield_curve(Bs)
        i = int(np.argmin(np.abs(ys - target)))
        return float(Bs[i]), float(ys[i])


# ----------------------------------------------------------------------------------
# entropy source
# ----------------------------------------------------------------------------------

def min_entropy(p1: float) -> float:
    """Min-entropy per bit of a Bernoulli(p1) source."""
    return float(-np.log2(max(p1, 1 - p1)))


def sample_raw_bits(phi_s: float, n_bits: int, rng: np.random.Generator) -> np.ndarray:
    """Emulate the product of ``n_bits`` independent radical pairs (1 = singlet product)."""
    return (rng.random(n_bits) < phi_s).astype(np.uint8)


def toeplitz_extract(raw: np.ndarray, out_len: int, rng: np.random.Generator) -> np.ndarray:
    """Universal-hash extraction with a public random Toeplitz matrix (Leftover Hash Lemma)."""
    from .amplify import toeplitz_hash
    seed = rng.integers(0, 2, raw.size + out_len - 1).astype(np.uint8)
    return toeplitz_hash(raw, seed, out_len)


def randomness_tests(bits: np.ndarray) -> dict:
    """Small battery of sanity tests (NIST SP 800-22 flavour): frequency, runs, serial."""
    from math import erfc, sqrt
    n = bits.size
    s = 2 * bits.astype(int) - 1
    # frequency (monobit)
    p_freq = erfc(abs(s.sum()) / sqrt(2 * n))
    # runs test
    pi = bits.mean()
    runs = 1 + int((bits[1:] != bits[:-1]).sum())
    if abs(pi - 0.5) >= 2 / sqrt(n):
        p_runs = 0.0
    else:
        p_runs = erfc(abs(runs - 2 * n * pi * (1 - pi)) / (2 * sqrt(2 * n) * pi * (1 - pi)))
    # serial (2-bit overlapping) chi-square
    pairs = bits[:-1] * 2 + bits[1:]
    counts = np.bincount(pairs, minlength=4)
    chi = ((counts - (n - 1) / 4) ** 2 / ((n - 1) / 4)).sum()
    from scipy.stats import chi2
    p_serial = float(chi2.sf(chi, 3))
    return {"n": int(n), "bias": float(pi), "p_frequency": float(p_freq),
            "p_runs": float(p_runs), "p_serial": p_serial}
