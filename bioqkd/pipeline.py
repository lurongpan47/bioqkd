"""End-to-end BioQKD session.

    radical-pair entropy  ─►  basis / bit / intensity choices (Alice & Bob)
    decoy-state BB84      ─►  sifted key + per-block telemetry
    immune monitor        ─►  innate + adaptive + memory  (abort on anomaly)
    Cascade               ─►  reconciled key, leak counted
    verification          ─►  universal-hash check (eps_cor)
    Toeplitz PA           ─►  final key of length ℓ
    DNA vault             ─►  long-term OTP storage (encode → channel → decode)
    OTP + one-time MAC    ─►  sealed message
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import bb84, immune, radical_pair, reconcile, amplify, dna, crypto


@dataclass
class SessionReport:
    blocks: int
    n_sifted: int
    qber: float
    gains: Dict[str, float]
    decoy: Dict[str, float]
    anomalies: int
    aborted: bool
    leak_ec: int
    residual_errors: int
    final_key_bits: int
    key_rate_per_pulse: float
    entropy_source: Dict[str, float]
    vault: Dict[str, float] = field(default_factory=dict)
    message_ok: Optional[bool] = None


def run_session(p: bb84.QKDParams, n_blocks: int = 10, n_pulses: int = 2_000_000,
                eve: Optional[bb84.Eve] = None, monitor: Optional[immune.ImmuneMonitor] = None,
                calibration_blocks: int = 60, seed: int = 0, message: bytes = b"",
                vault_p_sub: float = 0.01, vault_p_drop: float = 0.05, vault_copies: int = 3,
                eps_cor: float = 1e-15, eps_pa: float = 1e-10, hoeffding_eps: float = 1e-10,
                abort_after: int = 2, verbose: bool = False) -> SessionReport:
    """Run one BioQKD session.

    ``abort_after``: number of *consecutive* adaptive alarms needed to abort — the
    two-signal model of lymphocyte activation (antigen + co-stimulation).  An innate
    alarm (gross deviation) aborts immediately.  Alarmed blocks are never used as key.
    """
    rng = np.random.default_rng(seed)

    # ---- 1. entropy: a radical-pair "quantum coin" feeds the protocol RNG ----------------
    rp = radical_pair.RadicalPairModel()
    B_star, phi = rp.operating_field()
    raw = radical_pair.sample_raw_bits(phi, 4096, rng)
    hmin = radical_pair.min_entropy(phi)
    ext = radical_pair.toeplitz_extract(raw, int(raw.size * hmin * 0.9), rng)
    # the extracted bits seed the (numpy) generator used for all protocol choices
    rng = np.random.default_rng(int.from_bytes(np.packbits(ext[:256]).tobytes(), "big"))
    entropy_info = {"B_star_uT": B_star * 1e6, "phi_s": phi, "hmin_per_pair": hmin,
                    "raw_bits": int(raw.size), "extracted_bits": int(ext.size)}

    # ---- 2. immune calibration on a trusted link (no Eve) ------------------------------
    if monitor is None:
        cal = np.array([bb84.simulate_block(p, n_pulses, rng=rng).features(p)
                        for _ in range(calibration_blocks)])
        monitor = immune.ImmuneMonitor(seed=seed).fit(cal)

    # ---- 3. quantum phase with live monitoring ------------------------------------------
    alice, bob = [], []
    counts = {"mu": 0, "nu": 0}
    gsum = {k: 0.0 for k in ("Q_mu", "Q_nu", "Q_vac")}
    esum = {k: 0.0 for k in ("E_mu", "E_nu", "E_vac")}
    anomalies, aborted, used, streak = 0, False, 0, 0
    for b in range(n_blocks):
        blk = bb84.simulate_block(p, n_pulses, eve=eve, rng=rng)
        x = blk.features(p)
        if monitor.is_anomalous(x):
            anomalies += 1
            streak += 1
            monitor.respond(x)          # clonal selection: remember this antigen
            if verbose:
                print(f"block {b}: ALARM (score {monitor.score(x):.2f}, innate={monitor.innate(x)})")
            if monitor.innate(x) or streak >= abort_after:
                aborted = True
                break
            continue                    # quarantine the block, keep listening
        streak = 0
        used += 1
        alice.append(blk.alice_sifted); bob.append(blk.bob_sifted)
        for k in gsum: gsum[k] += blk.gains[k]
        for k in esum: esum[k] += blk.qbers[k]
        counts["mu"] += int(round(n_pulses * p.p_mu)); counts["nu"] += int(round(n_pulses * p.p_nu))
    if used == 0:
        return SessionReport(blocks=0, n_sifted=0, qber=float("nan"), gains={}, decoy={},
                             anomalies=anomalies, aborted=True, leak_ec=0, residual_errors=0,
                             final_key_bits=0, key_rate_per_pulse=0.0, entropy_source=entropy_info)
    gains = {k: v / used for k, v in gsum.items()}
    qbers = {k: v / used for k, v in esum.items()}
    A = np.concatenate(alice); Bb = np.concatenate(bob)
    n_sifted = A.size

    # ---- 4. reconciliation + verification ---------------------------------------------
    qber_est = float((A[:2000] != Bb[:2000]).mean())          # sample estimate (public)
    rc = reconcile.cascade(A, Bb, max(qber_est, 0.005), seed=seed)
    leak = rc.leaked + 2000                                    # sampled bits are disclosed
    verified = hashlib.sha256(A.tobytes()).digest() == hashlib.sha256(rc.corrected.tobytes()).digest()
    leak += 256

    # ---- 5. privacy amplification -----------------------------------------------------
    est = bb84.decoy_estimate(gains, qbers, p, hoeffding_eps=hoeffding_eps,
                              n_mu=counts["mu"], n_nu=counts["nu"])
    ell = amplify.final_key_length(n_sifted, gains["Q_mu"], est["Q1_L"], est["e1_U"],
                                   leak, eps_cor, eps_pa) if verified else 0
    key, _ = amplify.privacy_amplify(rc.corrected, ell, rng) if ell > 0 else (np.zeros(0, np.uint8), None)
    rate = ell / (used * n_pulses)
    report = SessionReport(blocks=used, n_sifted=n_sifted, qber=qbers["E_mu"], gains=gains,
                           decoy=est, anomalies=anomalies, aborted=aborted, leak_ec=leak,
                           residual_errors=rc.residual_errors, final_key_bits=int(ell),
                           key_rate_per_pulse=rate, entropy_source=entropy_info)

    # ---- 6. DNA vault round trip + sealed message ---------------------------------------
    if ell >= 8 * 64:
        key_bytes = np.packbits(key).tobytes()
        vault = dna.DNAVault()
        oligos = vault.encode(key_bytes)
        bag = dna.synthesis_sequencing_channel(oligos, vault_p_sub, vault_p_drop, vault_copies, rng)
        recovered, st = vault.decode(bag)
        report.vault = {"oligos": len(oligos), "oligo_nt": vault.oligo_length_nt,
                        "max_homopolymer": max(dna.max_homopolymer(o) for o in oligos),
                        "recovered_ok": recovered == key_bytes, **st}
        if message and recovered == key_bytes:
            need = crypto.key_bits_required(len(message))
            if need <= ell:
                ks_a = crypto.KeyStream(np.unpackbits(np.frombuffer(recovered, np.uint8)))
                ks_b = crypto.KeyStream(key)
                sealed = crypto.seal(message, ks_a)
                try:
                    report.message_ok = crypto.open_sealed(sealed, ks_b) == message
                except ValueError:
                    report.message_ok = False
    return report
