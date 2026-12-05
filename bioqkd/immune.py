"""Artificial-immune-system (AIS) monitor for QKD telemetry.

Biological analogy
------------------
The adaptive immune system discriminates *self* from *non-self* without a catalogue of
pathogens: T-cells that react to self are deleted in the thymus (negative selection,
Forrest et al. 1994), and lymphocytes that bind an antigen proliferate and mutate
(clonal selection / affinity maturation, de Castro & Von Zuben 2002), leaving memory
cells.  We map

    self          -> per-block QKD feature vectors recorded during trusted calibration
    detector      -> hypersphere in z-scored feature space that does NOT cover self
    antigen       -> a live block whose feature vector falls inside a detector
    memory cell   -> detectors that fired on confirmed anomalies (kept, sharpened)

Two baselines are provided for honest comparison:
    * ``StaticQBERThreshold``  — abort if E_mu > 11 %  (textbook BB84)
    * ``MahalanobisMonitor``   — chi-square on the calibration Gaussian

The AIS monitor is *not* a security proof and does not replace privacy amplification;
it is an early-warning layer whose job is to reduce time-to-abort and to flag violations
of the assumptions on which the security proof rests (e.g. detector-efficiency
mismatch, which leaves QBER untouched).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


class StaticQBERThreshold:
    name = "static_qber"

    def __init__(self, threshold: float = 0.11, qber_index: int = 3):
        self.threshold = threshold
        self.idx = qber_index

    def fit(self, self_set: np.ndarray):
        return self

    def score(self, x: np.ndarray) -> float:
        return float(x[self.idx] / self.threshold)

    def is_anomalous(self, x: np.ndarray) -> bool:
        return bool(x[self.idx] > self.threshold)


class MahalanobisMonitor:
    name = "mahalanobis"

    def __init__(self, quantile: float = 0.999):
        self.quantile = quantile

    def fit(self, self_set: np.ndarray):
        self.mean = self_set.mean(0)
        cov = np.cov(self_set.T) + 1e-9 * np.eye(self_set.shape[1])
        self.icov = np.linalg.pinv(cov)
        d = np.array([self._d2(x) for x in self_set])
        self.thresh = float(np.quantile(d, self.quantile)) * 1.5
        return self

    def _d2(self, x):
        v = x - self.mean
        return float(v @ self.icov @ v)

    def score(self, x):
        return self._d2(x) / self.thresh

    def is_anomalous(self, x):
        return self._d2(x) > self.thresh


@dataclass
class Detector:
    center: np.ndarray
    radius: float
    hits: int = 0
    memory: bool = False


class ImmuneMonitor:
    """V-detector negative selection (Ji & Dasgupta 2004) + clonal selection.

    Parameters
    ----------
    n_detectors : target number of detectors after negative selection
    self_radius : radius (in z-score units) of the self hyperspheres
    max_radius  : cap on detector radius
    coverage_box: sampling box half-width (z-score units) for candidate detectors
    clone_rate  : clones produced per detector hit (affinity maturation)
    """
    name = "immune"

    def __init__(self, n_detectors: int = 3000, self_radius: Optional[float] = None,
                 max_radius: float = np.inf, coverage_box: float = 60.0,
                 clone_rate: int = 5, boundary_frac: float = 0.9,
                 self_quantile: float = 0.995, innate_factor: float = 4.0, seed: int = 0):
        self.n_detectors = n_detectors
        self.innate_factor = innate_factor      # innate layer: gross non-self sentinel
        self.self_radius = self_radius
        self.max_radius = max_radius
        self.coverage_box = coverage_box          # outer placement distance of detectors
        self.clone_rate = clone_rate
        self.boundary_frac = boundary_frac
        self.self_quantile = self_quantile
        self.rng = np.random.default_rng(seed)
        self.detectors: List[Detector] = []

    # --- normalisation (covariance whitening) -----------------------------------
    def _z(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) @ self.W

    # --- negative selection ----------------------------------------------------
    def fit(self, self_set: np.ndarray, max_tries: int = 400_000):
        self_set = np.asarray(self_set, dtype=float)
        self.mean = self_set.mean(0)
        cov = np.cov(self_set.T) + 1e-12 * np.eye(self_set.shape[1])
        evals, evecs = np.linalg.eigh(cov)
        evals = np.maximum(evals, 1e-12 * evals.max())
        self.W = evecs @ np.diag(evals ** -0.5) @ evecs.T        # ZCA whitening
        self.self_z = self._z(self_set)
        d = self.self_z.shape[1]
        n = self.self_z.shape[0]
        if self.self_radius is None:
            # leave-one-out nearest-neighbour distance quantile defines the self radius
            D = np.linalg.norm(self.self_z[:, None, :] - self.self_z[None, :, :], axis=2)
            D[np.arange(n), np.arange(n)] = np.inf
            self.self_radius = float(np.quantile(D.min(1), self.self_quantile))
        self.detectors = []
        tries = 0
        while len(self.detectors) < self.n_detectors and tries < max_tries:
            tries += 1
            if self.rng.random() < self.boundary_frac:
                # boundary sampling: a random direction and distance from a random self cell
                s = self.self_z[self.rng.integers(n)]
                u = self.rng.normal(size=d)
                u /= np.linalg.norm(u)
                # log-uniform placement distance: near detectors are precise, far
                # detectors have large radii and behave like half-spaces (needed in
                # high dimension, where random-direction small spheres cannot cover
                # the non-self shell).
                rho = np.exp(self.rng.uniform(np.log(1.05 * self.self_radius),
                                              np.log(self.coverage_box)))
                c = s + rho * u
            else:
                c = self.rng.uniform(-self.coverage_box, self.coverage_box, d)
            dist = np.linalg.norm(self.self_z - c, axis=1).min()
            r = dist - self.self_radius                 # V-detector: radius to nearest self
            if r <= 0:
                continue                                 # would recognise self -> deleted
            r = min(r, self.max_radius)
            # avoid redundant detectors fully inside an existing one
            if any(np.linalg.norm(det.center - c) + r <= det.radius for det in self.detectors):
                continue
            self.detectors.append(Detector(center=c, radius=r))
        self._centers = np.array([d.center for d in self.detectors])
        self._radii = np.array([d.radius for d in self.detectors])
        return self

    # --- recognition -----------------------------------------------------------
    def _match(self, z: np.ndarray) -> np.ndarray:
        dist = np.linalg.norm(self._centers - z, axis=1)
        return dist <= self._radii

    def score(self, x: np.ndarray) -> float:
        """Continuous anomaly score: distance to nearest self in units of self_radius."""
        z = self._z(np.asarray(x, dtype=float))
        return float(np.linalg.norm(self.self_z - z, axis=1).min() / self.self_radius)

    def innate(self, x: np.ndarray) -> bool:
        """Innate layer (cf. pattern-recognition receptors): anything grossly outside
        the self cloud is rejected without consulting the adaptive detectors."""
        return self.score(x) > self.innate_factor

    def adaptive(self, x: np.ndarray) -> bool:
        z = self._z(np.asarray(x, dtype=float))
        return bool(self._match(z).any())

    def is_anomalous(self, x: np.ndarray) -> bool:
        return self.innate(x) or self.adaptive(x)

    # --- clonal selection (affinity maturation) ----------------------------------
    def respond(self, x: np.ndarray):
        """Clone and mutate the detectors that recognised ``x``; the best clone (the one
        closest to the antigen that still avoids self) becomes a memory cell.  This is
        what gives the immune response its *secondary* speed-up: the same attack seen
        again is recognised by a tighter, closer detector."""
        z = self._z(np.asarray(x, dtype=float))
        hit = np.where(self._match(z))[0]
        if hit.size == 0:
            return 0
        new = []
        for i in hit:
            det = self.detectors[i]
            det.hits += 1
            for _ in range(self.clone_rate):
                # mutate towards the antigen (affinity maturation) with small noise
                u = self.rng.uniform(0.3, 1.0)
                c = det.center + u * (z - det.center) + self.rng.normal(0, 0.2, det.center.shape)
                r = np.linalg.norm(self.self_z - c, axis=1).min() - self.self_radius
                if r > 0 and np.linalg.norm(c - z) <= r:
                    new.append(Detector(center=c, radius=min(r, self.max_radius), memory=True, hits=1))
        if new:
            best = min(new, key=lambda d: np.linalg.norm(d.center - z))
            self.detectors.append(best)
            self._centers = np.vstack([self._centers, best.center])
            self._radii = np.append(self._radii, best.radius)
        return len(new)

    # --- diagnostics -------------------------------------------------------------
    def coverage(self, shell: float = 2.0, n_samples: int = 2000) -> float:
        """Fraction of non-self points at distance ``shell`` * self_radius from a random
        self cell (random direction) that are recognised by at least one detector."""
        d = self._centers.shape[1]
        n = self.self_z.shape[0]
        hit = tot = 0
        for _ in range(n_samples):
            u = self.rng.normal(size=d)
            u /= np.linalg.norm(u)
            p = self.self_z[self.rng.integers(n)] + shell * self.self_radius * u
            if np.linalg.norm(self.self_z - p, axis=1).min() > self.self_radius:
                tot += 1
                hit += int(self._match(p).any())
        return hit / max(tot, 1)


def evaluate_monitor(monitor, self_feats: np.ndarray, attack_feats: np.ndarray):
    """Return (false-positive rate on held-out self, detection rate on attack blocks)."""
    fp = np.mean([monitor.is_anomalous(x) for x in self_feats])
    tp = np.mean([monitor.is_anomalous(x) for x in attack_feats]) if len(attack_feats) else float("nan")
    return float(fp), float(tp)
