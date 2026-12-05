"""Decoy-state BB84 simulator with weak coherent pulses (WCP).

The physical model follows Ma, Qi, Zhao & Lo, *Practical decoy state for quantum key
distribution*, Phys. Rev. A 72, 012326 (2005):

    Y_n   = 1 - (1 - Y_0)(1 - eta)^n                    (yield of an n-photon pulse)
    Q_mu  = sum_n P(n|mu) Y_n = Y_0 + 1 - exp(-eta mu)   (gain of intensity mu)
    E_mu Q_mu = e_0 Y_0 + e_det (1 - exp(-eta mu))      (QBER of intensity mu)

Secret-key rate (GLLP with decoy estimation, asymptotic):

    R = q { -Q_mu f H2(E_mu) + Q_1 [1 - H2(e_1)] }

with Y_1 and e_1 bounded from the vacuum + weak decoy data.

Everything is simulated *per pulse* with numpy so that eavesdropping strategies can act
on the actual photon-number distribution rather than on closed-form gains.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict, Any

import numpy as np


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------

def h2(p: np.ndarray | float) -> np.ndarray | float:
    """Binary entropy in bits, safe at 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def channel_transmittance(distance_km: float, loss_db_per_km: float = 0.2,
                          detector_efficiency: float = 0.1) -> float:
    return 10 ** (-loss_db_per_km * distance_km / 10.0) * detector_efficiency


# ----------------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------------

@dataclass
class QKDParams:
    """Physical and protocol parameters of the decoy-state BB84 link."""
    distance_km: float = 50.0
    loss_db_per_km: float = 0.2
    detector_efficiency: float = 0.1
    dark_count: float = 1e-5          # per detector per gate
    misalignment: float = 0.015       # e_det: optical misalignment error
    mu: float = 0.5                   # signal intensity
    nu: float = 0.1                   # weak decoy intensity
    p_mu: float = 0.7                 # probability of sending signal
    p_nu: float = 0.2                 # probability of sending decoy
    p_vac: float = 0.1                # probability of sending vacuum
    f_ec: float = 1.16                # error-correction inefficiency
    q_sift: float = 0.5               # basis-sifting factor

    @property
    def eta(self) -> float:
        return channel_transmittance(self.distance_km, self.loss_db_per_km,
                                     self.detector_efficiency)

    @property
    def y0(self) -> float:
        # two detectors; a vacuum pulse registers a click if either fires
        return 1 - (1 - self.dark_count) ** 2


# ----------------------------------------------------------------------------------
# eavesdropper models
# ----------------------------------------------------------------------------------

class Eve:
    """Base class: identity (no attack)."""
    name = "none"

    def apply(self, rng: np.random.Generator, n: np.ndarray, basis: np.ndarray,
              bit: np.ndarray, eta: float, p: "QKDParams"):
        """Return (n_forwarded, basis, bit, per_pulse_transmittance, bob_eff_bias)."""
        return n, basis, bit, np.full(n.shape, eta), None


class InterceptResend(Eve):
    """Eve measures a fraction ``frac`` of non-empty pulses in a random basis and
    re-sends a single photon prepared in her measured state.  With ``stealthy=True``
    she re-attenuates so that Bob's gain is unchanged (she sits at Bob's door and
    forwards with transmittance ``eta``); otherwise she forwards losslessly, which
    *increases* Bob's gain — an anomaly that a monitor can see even when QBER stays
    below threshold."""
    name = "intercept_resend"

    def __init__(self, frac: float = 0.2, stealthy: bool = True):
        self.frac = frac
        self.stealthy = stealthy

    def apply(self, rng, n, basis, bit, eta, p):
        N = n.shape[0]
        tr = np.full(N, eta)
        hit = (rng.random(N) < self.frac) & (n >= 1)
        eve_basis = rng.integers(0, 2, N)
        eve_bit = np.where(eve_basis == basis, bit, rng.integers(0, 2, N))
        basis = np.where(hit, eve_basis, basis)
        bit = np.where(hit, eve_bit, bit)
        # Eve resends ONE photon in her state.  She has effectively replaced the pulse.
        n = np.where(hit, 1, n)
        tr = np.where(hit, eta if self.stealthy else 1.0, tr)
        return n, basis, bit, tr, None


class PhotonNumberSplitting(Eve):
    """Photon-number-splitting attack.

    For every multi-photon pulse Eve keeps one photon in quantum memory and forwards the
    rest through a lossless channel.  Single-photon pulses are blocked with probability
    ``block_single``.  To keep the signal gain unchanged she forwards multi-photon
    pulses with transmittance ``t_forward`` (solved numerically by :func:`stealth_pns`).
    Decoy states expose the attack because the *ratio* of decoy to signal gain departs
    from the Poissonian expectation."""
    name = "pns"

    def __init__(self, t_forward: float = 1.0, block_single: float = 1.0):
        self.t_forward = t_forward
        self.block_single = block_single

    def apply(self, rng, n, basis, bit, eta, p):
        N = n.shape[0]
        tr = np.full(N, eta)
        multi = n >= 2
        single = n == 1
        n = np.where(multi, n - 1, n)
        tr = np.where(multi, self.t_forward, tr)
        blocked = single & (rng.random(N) < self.block_single)
        n = np.where(blocked, 0, n)
        tr = np.where(single & ~blocked, 1.0, tr)
        return n, basis, bit, tr, None


class DetectorEfficiencyMismatch(Eve):
    """Time-shift / efficiency-mismatch style attack (Qi et al. 2007, Zhao et al. 2008).

    Eve manipulates the arrival time so that Bob's two detectors have unequal efficiency
    for a fraction of pulses, which skews the bit balance without raising the QBER.  We
    model it as a bit-dependent multiplicative efficiency on Bob's side."""
    name = "efficiency_mismatch"

    def __init__(self, mismatch: float = 0.3, frac: float = 0.5):
        self.mismatch = mismatch
        self.frac = frac

    def apply(self, rng, n, basis, bit, eta, p):
        N = n.shape[0]
        tr = np.full(N, eta)
        hit = rng.random(N) < self.frac
        # efficiency multiplier for detector "1" relative to detector "0"
        eff_bias = np.where(hit, 1.0 - self.mismatch, 1.0)
        return n, basis, bit, tr, eff_bias


def stealth_pns(p: QKDParams, rng: Optional[np.random.Generator] = None) -> PhotonNumberSplitting:
    """Return a PNS attacker tuned so that the *signal* gain Q_mu is (approximately)
    preserved, i.e. the attack is invisible to a gain monitor without decoys."""
    mu, eta = p.mu, p.eta
    target = p.y0 + 1 - np.exp(-eta * mu)
    ks = np.arange(2, 40)
    pk = np.exp(-mu) * mu ** ks / np.array([_fact(k) for k in ks], dtype=float)

    def gain(t):
        # blocked singles contribute nothing; multi-photon pulses forward k-1 photons
        return p.y0 + np.sum(pk * (1 - (1 - t) ** (ks - 1)))

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gain(mid) < target:
            lo = mid
        else:
            hi = mid
    return PhotonNumberSplitting(t_forward=0.5 * (lo + hi), block_single=1.0)


def _fact(k):
    import math
    return math.factorial(int(k))


# ----------------------------------------------------------------------------------
# block simulation
# ----------------------------------------------------------------------------------

@dataclass
class BlockResult:
    """Observable statistics of one block plus the sifted signal-state bits."""
    n_pulses: int
    gains: Dict[str, float]            # Q_mu, Q_nu, Q_vac
    qbers: Dict[str, float]            # E_mu, E_nu, E_vac(=~0.5)
    qber_basis: Dict[str, float]       # E_Z, E_X (signal states)
    clicks_basis: Dict[str, int]       # clicks in Bob's Z / X basis (signal states)
    bit_balance: float                 # fraction of 1s in Bob's sifted signal bits
    alice_sifted: np.ndarray
    bob_sifted: np.ndarray
    eve_name: str = "none"
    extra: Dict[str, Any] = field(default_factory=dict)

    # --- feature vector used by the immune monitor -------------------------------
    FEATURES = ("Q_mu", "Q_nu", "Q_vac", "E_mu", "E_nu", "E_Z", "E_X",
                "bit_balance", "basis_click_ratio", "decoy_ratio", "Y1_L", "e1_U")

    def features(self, p: QKDParams) -> np.ndarray:
        est = decoy_estimate(self.gains, self.qbers, p)
        cz, cx = self.clicks_basis["Z"], self.clicks_basis["X"]
        return np.array([
            self.gains["Q_mu"], self.gains["Q_nu"], self.gains["Q_vac"],
            self.qbers["E_mu"], self.qbers["E_nu"],
            self.qber_basis["Z"], self.qber_basis["X"],
            self.bit_balance,
            cz / max(cz + cx, 1),
            self.gains["Q_nu"] / max(self.gains["Q_mu"], 1e-12),
            est["Y1_L"], est["e1_U"],
        ], dtype=float)


def simulate_block(p: QKDParams, n_pulses: int = 2_000_000, eve: Optional[Eve] = None,
                   rng: Optional[np.random.Generator] = None) -> BlockResult:
    """Simulate ``n_pulses`` WCP pulses through the channel and Bob's detectors."""
    rng = rng if rng is not None else np.random.default_rng()
    eve = eve or Eve()
    N = int(n_pulses)
    eta = p.eta

    # --- Alice -------------------------------------------------------------------
    kind = rng.choice(3, size=N, p=[p.p_mu, p.p_nu, p.p_vac])      # 0=mu 1=nu 2=vac
    intensity = np.array([p.mu, p.nu, 0.0])[kind]
    basis = rng.integers(0, 2, N)                                   # 0=Z 1=X
    bit = rng.integers(0, 2, N)
    n = rng.poisson(intensity)

    # --- Eve ---------------------------------------------------------------------
    n, basis_s, bit_s, tr, eff_bias = eve.apply(rng, n, basis, bit, eta, p)

    # --- channel + detectors -----------------------------------------------------
    arrived = rng.binomial(n, tr)
    bob_basis = rng.integers(0, 2, N)
    same = bob_basis == basis_s
    # photons measured in the right basis go to detector `bit_s` (flip with misalignment)
    # photons measured in the wrong basis go to a random detector.
    flip = rng.random(N) < p.misalignment
    photon_bit = np.where(same, bit_s ^ flip, rng.integers(0, 2, N))
    # Efficiency-mismatch attack: photons routed to detector 1 are lost with prob mismatch
    if eff_bias is not None:
        keep = rng.random(N) < np.where(photon_bit == 1, eff_bias, 1.0)
        arrived = np.where(keep, arrived, 0)
    # Multi-photon arrivals in the wrong basis can produce double clicks; we assign a
    # random bit in that case (standard squashing).
    photon_click = arrived >= 1
    dark0 = rng.random(N) < p.dark_count
    dark1 = rng.random(N) < p.dark_count
    click = photon_click | dark0 | dark1
    # bit assignment: photon dominates; pure dark counts give a random bit; double clicks random
    double = (dark0 & dark1) | (photon_click & ((photon_bit == 0) & dark1 | (photon_bit == 1) & dark0))
    bob_bit = np.where(photon_click, photon_bit, np.where(dark0, 0, 1))
    bob_bit = np.where(double, rng.integers(0, 2, N), bob_bit)

    # --- sifting & statistics (Alice's ORIGINAL basis/bit define the sifted key) -----
    sift = click & (bob_basis == basis)
    gains, qbers = {}, {}
    for k, name in enumerate(("mu", "nu", "vac")):
        m = kind == k
        q = click[m].mean() if m.any() else 0.0
        s = sift & m
        e = (bob_bit[s] != bit[s]).mean() if s.any() else 0.5
        gains[f"Q_{name}"] = float(q)
        qbers[f"E_{name}"] = float(e)
    sig = sift & (kind == 0)
    ez = (bob_bit[sig & (basis == 0)] != bit[sig & (basis == 0)]).mean() if (sig & (basis == 0)).any() else 0.0
    ex = (bob_bit[sig & (basis == 1)] != bit[sig & (basis == 1)]).mean() if (sig & (basis == 1)).any() else 0.0
    cz = int((click & (kind == 0) & (bob_basis == 0)).sum())
    cx = int((click & (kind == 0) & (bob_basis == 1)).sum())
    return BlockResult(
        n_pulses=N, gains=gains, qbers=qbers,
        qber_basis={"Z": float(ez), "X": float(ex)},
        clicks_basis={"Z": cz, "X": cx},
        bit_balance=float(bob_bit[sig].mean()) if sig.any() else 0.5,
        alice_sifted=bit[sig].astype(np.uint8), bob_sifted=bob_bit[sig].astype(np.uint8),
        eve_name=eve.name,
    )


# ----------------------------------------------------------------------------------
# decoy-state estimation and key rate
# ----------------------------------------------------------------------------------

def theoretical_stats(p: QKDParams) -> Dict[str, float]:
    eta, y0, e0 = p.eta, p.y0, 0.5
    out = {}
    for name, m in (("mu", p.mu), ("nu", p.nu), ("vac", 0.0)):
        q = y0 + 1 - np.exp(-eta * m)
        e = (e0 * y0 + p.misalignment * (1 - np.exp(-eta * m))) / q
        out[f"Q_{name}"], out[f"E_{name}"] = float(q), float(e)
    out["Y1"] = float(1 - (1 - y0) * (1 - eta))
    out["e1"] = float((e0 * y0 + p.misalignment * eta) / out["Y1"])
    return out


def chernoff_bounds(x: float, eps: float) -> tuple:
    """Lower/upper bounds on the expectation of a sum of independent Bernoulli
    variables given the observed value ``x`` (Chernoff-type, beta = ln(1/eps)):

        x_L = x - sqrt(2 beta x),   x_U = x + beta + sqrt(2 beta x + beta^2)

    (cf. Zhang, Zhao, Razavi & Ma, PRA 95, 012333 (2017), Appendix)."""
    beta = np.log(1 / eps)
    x = max(float(x), 0.0)
    return max(x - np.sqrt(2 * beta * x), 0.0), x + beta + np.sqrt(2 * beta * x + beta ** 2)


def decoy_estimate(gains: Dict[str, float], qbers: Dict[str, float], p: QKDParams,
                   hoeffding_eps: Optional[float] = None, n_mu: Optional[int] = None,
                   n_nu: Optional[int] = None, n_vac: Optional[int] = None) -> Dict[str, float]:
    """Vacuum + weak decoy bounds (Ma et al. 2005, Eqs. 34–37).

    If ``hoeffding_eps`` (the failure probability of the statistical bounds) and the
    pulse counts are given, every observed count is replaced by its pessimistic
    Chernoff bound (:func:`chernoff_bounds`) before the decoy formulas are applied."""
    mu, nu = p.mu, p.nu
    Qmu, Qnu, Y0 = gains["Q_mu"], gains["Q_nu"], gains["Q_vac"]
    Emu, Enu = qbers["E_mu"], qbers["E_nu"]
    e0 = 0.5
    if hoeffding_eps is not None and n_mu and n_nu:
        n_vac = n_vac or int(n_mu * p.p_vac / p.p_mu)
        _, xmu_u = chernoff_bounds(Qmu * n_mu, hoeffding_eps)
        xnu_l, xnu_u = chernoff_bounds(Qnu * n_nu, hoeffding_eps)
        x0_l, x0_u = chernoff_bounds(Y0 * n_vac, hoeffding_eps)
        # sifted error count of the decoy states (half the clicks are sifted)
        _, mnu_u = chernoff_bounds(Enu * Qnu * n_nu * p.q_sift, hoeffding_eps)
        Qmu_u, Qnu_l = xmu_u / n_mu, xnu_l / n_nu
        Y0_u, Y0_l = x0_u / n_vac, x0_l / n_vac
        EQnu_u = mnu_u / (n_nu * p.q_sift)
    else:
        Qmu_u, Qnu_l, Y0_u, Y0_l, EQnu_u = Qmu, Qnu, Y0, Y0, Enu * Qnu
    Y1_L = mu / (mu * nu - nu ** 2) * (
        Qnu_l * np.exp(nu) - Qmu_u * np.exp(mu) * nu ** 2 / mu ** 2
        - (mu ** 2 - nu ** 2) / mu ** 2 * Y0_u)
    Y1_L = float(max(Y1_L, 1e-12))
    e1_U = (EQnu_u * np.exp(nu) - e0 * Y0_l) / (Y1_L * nu)
    e1_U = float(np.clip(e1_U, 0.0, 0.5))
    Q1_L = float(Y1_L * mu * np.exp(-mu))
    return {"Y1_L": Y1_L, "e1_U": e1_U, "Q1_L": Q1_L}


def key_rate(gains: Dict[str, float], qbers: Dict[str, float], p: QKDParams, **kw) -> float:
    """Asymptotic GLLP secret-key rate per pulse (signal states only)."""
    est = decoy_estimate(gains, qbers, p, **kw)
    Qmu, Emu = gains["Q_mu"], qbers["E_mu"]
    r = p.q_sift * (-Qmu * p.f_ec * h2(Emu) + est["Q1_L"] * (1 - h2(est["e1_U"])))
    return float(max(r, 0.0))


def theoretical_key_rate(p: QKDParams) -> float:
    th = theoretical_stats(p)
    gains = {k: th[k] for k in ("Q_mu", "Q_nu", "Q_vac")}
    qbers = {k: th[k] for k in ("E_mu", "E_nu", "E_vac")}
    return key_rate(gains, qbers, p)
