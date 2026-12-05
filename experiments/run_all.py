"""Reproduce every figure and number in the paper.

    python experiments/run_all.py            # ~10 min on a laptop
    python experiments/run_all.py --quick    # ~2 min, fewer blocks

Outputs: figures/*.png, results/results.json
"""
from __future__ import annotations

import argparse, json, time, os, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bioqkd import bb84, immune, radical_pair, reconcile, amplify, dna, pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"; RES = ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); args = ap.parse_args()
Q = args.quick
results = {"quick": Q}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# =====================================================================================
# 1. key rate vs distance: theory, simulation, finite-key
# =====================================================================================
log("fig1: key rate vs distance")
dists = np.linspace(0, 140, 57)
p0 = bb84.QKDParams()
asym = [bb84.theoretical_key_rate(bb84.QKDParams(distance_km=d)) for d in dists]
fin = {}
for N in (1e8, 1e9, 1e10):
    rates = []
    for d in dists:
        p = bb84.QKDParams(distance_km=d); th = bb84.theoretical_stats(p)
        g = {k: th[k] for k in ("Q_mu", "Q_nu", "Q_vac")}; e = {k: th[k] for k in ("E_mu", "E_nu", "E_vac")}
        est = bb84.decoy_estimate(g, e, p, 1e-10, int(N * p.p_mu), int(N * p.p_nu))
        ns = int(N * p.p_mu * g["Q_mu"] * p.q_sift)
        leak = int(1.16 * ns * bb84.h2(e["E_mu"])) + 2256
        rates.append(amplify.final_key_length(ns, g["Q_mu"], est["Q1_L"], est["e1_U"], leak) / N)
    fin[N] = rates
sim_d = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
rng = np.random.default_rng(10)
sim_r = []
for d in sim_d:
    p = bb84.QKDParams(distance_km=d)
    nb = 4 if Q else 12
    blocks = [bb84.simulate_block(p, 2_000_000, rng=rng) for _ in range(nb)]
    def pooled(bl):
        g = {k: float(np.mean([b.gains[k] for b in bl])) for k in ("Q_mu", "Q_nu", "Q_vac")}
        e = {k: float(np.mean([b.qbers[k] for b in bl])) for k in ("E_mu", "E_nu", "E_vac")}
        return bb84.key_rate(g, e, p)
    full = pooled(blocks)
    jack = [pooled(blocks[:i] + blocks[i + 1:]) for i in range(nb)]
    err = float(np.sqrt((nb - 1) / nb * np.sum((np.array(jack) - np.mean(jack)) ** 2)))
    sim_r.append((float(full), err))
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.semilogy(dists, asym, "k-", label="GLLP asymptotic (theory)")
for N, c in zip((1e8, 1e9, 1e10), ("C3", "C1", "C2")):
    ax.semilogy(dists, np.maximum(fin[N], 1e-9), "--", color=c, label=rf"finite key, $N = 10^{{{int(np.log10(N))}}}$ pulses")
ax.errorbar(sim_d, [m for m, s in sim_r], [s for m, s in sim_r], fmt="o", color="C0", ms=4, label="per-pulse simulation (pooled blocks, jackknife error)")
ax.set_ylim(1e-7, 2e-2); ax.set_xlabel("fibre length (km)"); ax.set_ylabel("secret key rate (bit / pulse)")
ax.set_title("Decoy-state BB84, μ=0.5, ν=0.1, η_det=10 %, p_d=10⁻⁵, e_det=1.5 %", fontsize=8)
ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "fig1_keyrate_distance.png"); plt.close(fig)
results["keyrate"] = {"distances_km": sim_d, "sim_rate": sim_r,
                      "asym_at_50km": float(bb84.theoretical_key_rate(bb84.QKDParams(distance_km=50))),
                      "finite_1e9_at_50km": float(fin[1e9][np.argmin(abs(dists - 50))]),
                      "max_distance_asym_km": float(dists[np.array(asym) > 1e-7].max())}

# =====================================================================================
# 2. radical-pair entropy source
# =====================================================================================
log("fig2: radical pair")
rp = radical_pair.RadicalPairModel()
Bs = np.linspace(0, 2e-3, 400)
ys = rp.yield_curve(Bs)
B_star, phi = rp.operating_field()
ts = np.linspace(0, 8e-6, 3000)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
axs[0].plot(Bs * 1e6, ys, "C0"); axs[0].axhline(0.5, color="k", lw=.6, ls=":")
axs[0].axvspan(25, 65, color="C2", alpha=.15, label="geomagnetic range")
axs[0].plot([B_star * 1e6], [phi], "ro", label=f"B* = {B_star*1e6:.0f} µT, Φ_S = {phi:.3f}")
axs[0].set_xscale("symlog", linthresh=10); axs[0].set_xlabel("magnetic field B (µT)"); axs[0].set_ylabel("singlet yield Φ_S")
axs[0].set_title("radical pair: singlet yield vs field", fontsize=8); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)
for B, c, ls in ((0.0, "C7", "-"), (B_star, "C3", "-"), (2e-3, "C2", ":")):
    axs[1].plot(ts * 1e6, rp.singlet_probability(B, ts), color=c, lw=.8, ls=ls, label=f"B = {B*1e6:.0f} µT")
axs[1].plot(ts * 1e6, np.exp(-rp.k * ts), "k--", lw=.7, label=r"survival $e^{-kt}$")
axs[1].set_ylim(0, 1.05)
axs[1].set_xlabel("time (µs)"); axs[1].set_ylabel("P_S(t)")
axs[1].legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=4, frameon=False); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "fig2_radical_pair.png"); plt.close(fig)
rng = np.random.default_rng(11)
n_raw = 200_000 if Q else 1_000_000
raw = radical_pair.sample_raw_bits(phi, n_raw, rng)
hmin = radical_pair.min_entropy(phi)
ext = radical_pair.toeplitz_extract(raw, int(n_raw * hmin * 0.9), rng)
results["radical_pair"] = {"phi_zero_field": float(ys[0]), "phi_high_field": float(ys[-1]),
                           "B_star_uT": B_star * 1e6, "phi_star": phi, "hmin_per_pair": hmin,
                           "raw_tests": radical_pair.randomness_tests(raw),
                           "extracted_tests": radical_pair.randomness_tests(ext),
                           "a_A_MHz": rp.a_A / radical_pair.MHZ, "a_B_MHz": rp.a_B / radical_pair.MHZ, "k_per_s": rp.k}

# =====================================================================================
# 3. immune monitor vs baselines: detection rate vs attack strength
# =====================================================================================
log("fig3: immune monitor sweep")
p = bb84.QKDParams()
rng = np.random.default_rng(12)
NB = 1_000_000 if Q else 2_000_000
n_cal, n_test, n_att = (120, 40, 12) if Q else (300, 100, 30)
cal = np.array([bb84.simulate_block(p, NB, rng=rng).features(p) for _ in range(n_cal)])
test = np.array([bb84.simulate_block(p, NB, rng=rng).features(p) for _ in range(n_test)])
mons = {"static QBER (11 %)": immune.StaticQBERThreshold(),
        "Mahalanobis": immune.MahalanobisMonitor().fit(cal),
        "immune (primary)": immune.ImmuneMonitor(seed=0).fit(cal)}
fp = {k: float(np.mean([m.is_anomalous(x) for x in test])) for k, m in mons.items()}
fp["immune (full-coverage limit)"] = float(np.mean([mons["immune (primary)"].score(x) > 1 for x in test]))
log(f"   FP: {fp}")
sweeps = {
    "intercept–resend fraction (stealthy)": [(f, bb84.InterceptResend(f, True)) for f in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3)],
    "detector-efficiency mismatch": [(m, bb84.DetectorEfficiencyMismatch(m, 0.5)) for m in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)],
}
det = {}
for sweep, lst in sweeps.items():
    det[sweep] = {k: [] for k in list(mons) + ["immune (secondary)", "immune (full-coverage limit)"]}
    det[sweep]["x"] = [x for x, _ in lst]
    for x, eve in lst:
        feats = np.array([bb84.simulate_block(p, NB, eve, rng).features(p) for _ in range(n_att)])
        for k, m in mons.items():
            det[sweep][k].append(float(np.mean([m.is_anomalous(f) for f in feats])))
        det[sweep]["immune (full-coverage limit)"].append(float(np.mean([mons["immune (primary)"].score(f) > 1 for f in feats])))
        # secondary response: expose a fresh immune monitor to the first third, test on the rest
        im2 = immune.ImmuneMonitor(seed=0).fit(cal)
        k3 = max(n_att // 3, 1)
        for f in feats[:k3]:
            if im2.is_anomalous(f):
                im2.respond(f)
        det[sweep]["immune (secondary)"].append(float(np.mean([im2.is_anomalous(f) for f in feats[k3:]])))
    log(f"   {sweep}: " + str({k: det[sweep][k] for k in mons}))
pns_feats = np.array([bb84.simulate_block(p, NB, bb84.stealth_pns(p), rng).features(p) for _ in range(n_att)])
pns_det = {k: float(np.mean([m.is_anomalous(f) for f in pns_feats])) for k, m in mons.items()}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
styles = {"static QBER (11 %)": ("C7", "s", "-", 4, None), "Mahalanobis": ("C1", "^", "-", 4, None), "immune (primary)": ("C0", "o", "-", 5, None),
          "immune (secondary)": ("C3", "D", "--", 7, "none"), "immune (full-coverage limit)": ("C0", "x", ":", 5, None)}
for ax, (sweep, d) in zip(axs, det.items()):
    for k, (c, mk, ls, ms, mfc) in styles.items():
        ax.plot(d["x"], d[k], marker=mk, color=c, ms=ms, ls=ls, mfc=mfc if mfc else c, label=k)
    ax.set_xlabel(sweep); ax.set_ylabel("detection rate per block"); ax.set_ylim(-0.03, 1.03); ax.grid(alpha=.3)
axs[0].legend(fontsize=7); axs[0].set_title(f"false-positive rate on held-out self: {fp['immune (primary)']*100:.1f} % (immune), {fp['Mahalanobis']*100:.1f} % (Mahalanobis)", fontsize=7)
axs[1].set_title(f"(separate test) gain-preserving PNS at 50 km: immune {pns_det['immune (primary)']*100:.0f} %, Mahalanobis {pns_det['Mahalanobis']*100:.0f} %, static {pns_det['static QBER (11 %)']*100:.0f} %", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig3_immune_sweep.png"); plt.close(fig)
im = mons["immune (primary)"]
results["immune"] = {"n_calibration": n_cal, "n_test": n_test, "blocks_per_point": n_att, "pulses_per_block": NB,
                     "false_positive": fp, "self_radius": im.self_radius, "n_detectors": len(im.detectors),
                     "coverage_shell_1.5": im.coverage(1.5), "coverage_shell_2": im.coverage(2.0), "coverage_shell_3": im.coverage(3.0),
                     "sweeps": det, "pns": pns_det,
                     "qber_under_attack": {}}
# QBER actually produced by each stealthy attack strength (why the static threshold is blind)
for f in (0.05, 0.1, 0.2, 0.3):
    b = bb84.simulate_block(p, NB, bb84.InterceptResend(f, True), rng)
    results["immune"]["qber_under_attack"][f"IR_{f}"] = b.qbers["E_mu"]
for m in (0.15, 0.3, 0.5):
    b = bb84.simulate_block(p, NB, bb84.DetectorEfficiencyMismatch(m, 0.5), rng)
    results["immune"]["qber_under_attack"][f"EM_{m}"] = {"qber": b.qbers["E_mu"], "bit_balance": b.bit_balance}

# =====================================================================================
# 4. timeline: attack onset and detection latency
# =====================================================================================
log("fig4: timeline")
rng = np.random.default_rng(13)
n_pre, n_post = (20, 20) if Q else (40, 30)
scores, flags, qbers = [], [], []
im2 = immune.ImmuneMonitor(seed=1).fit(cal)
for i in range(n_pre + n_post):
    eve = bb84.InterceptResend(0.1, True) if i >= n_pre else None
    b = bb84.simulate_block(p, NB, eve, rng); x = b.features(p)
    scores.append(im2.score(x)); flags.append(im2.is_anomalous(x)); qbers.append(b.qbers["E_mu"])
    if flags[-1]:
        im2.respond(x)
first = next((i for i in range(n_pre, n_pre + n_post) if flags[i]), None)
fig, ax = plt.subplots(figsize=(6.4, 3.0)); ax2 = ax.twinx()
ax.plot(scores, "C0.-", lw=.8, label="immune score (nearest-self distance / r_self)")
ax.axhline(1, color="C0", ls=":", lw=.8, label="self boundary (score = 1)"); ax.axhline(im2.innate_factor, color="C3", ls=":", lw=.8, label="innate alarm (score = 4)")
ax.axvline(n_pre - .5, color="k", ls="--", lw=.8)
ax2.plot(np.array(qbers) * 100, "C1.-", lw=.8, label="QBER (%)"); ax2.axhline(11, color="C1", ls=":", lw=.8, label="11 % QBER abort threshold")
for i, f in enumerate(flags):
    if f: ax.plot(i, scores[i], "rx", ms=7, label="adaptive detector match" if i == first else None)
ax.set_xlabel("block (2·10⁶ pulses each)"); ax.set_ylabel("anomaly score"); ax2.set_ylabel("QBER (%)"); ax2.set_ylim(0, 12); ax.set_ylim(0, max(max(scores) * 1.15, im2.innate_factor + 0.5))
ax.set_title(f"10 % stealthy intercept–resend starts at block {n_pre}; first alarm at block {first} (QBER stays ≈ {np.mean(qbers[n_pre:])*100:.1f} % < 11 %)", fontsize=7)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left", framealpha=.8)
fig.tight_layout(); fig.savefig(FIG / "fig4_timeline.png"); plt.close(fig)
results["timeline"] = {"attack_onset_block": n_pre, "first_alarm_block": first,
                       "alarms_after_onset": int(sum(flags[n_pre:])), "false_alarms_before": int(sum(flags[:n_pre])),
                       "mean_qber_under_attack": float(np.mean(qbers[n_pre:]))}

# =====================================================================================
# 5. non-Gaussian self: two fibre regimes (Mahalanobis vs immune)
# =====================================================================================
log("fig5: bimodal self")
rng = np.random.default_rng(14)
pA, pB = bb84.QKDParams(distance_km=46), bb84.QKDParams(distance_km=54)
nA = n_cal // 2
calAB = np.array([bb84.simulate_block(pA if i % 2 else pB, NB, rng=rng).features(p) for i in range(2 * nA)])
testAB = np.array([bb84.simulate_block(pA if i % 2 else pB, NB, rng=rng).features(p) for i in range(n_test)])
mahaAB = immune.MahalanobisMonitor().fit(calAB); immAB = immune.ImmuneMonitor(seed=0).fit(calAB)
fpAB = {"Mahalanobis": float(np.mean([mahaAB.is_anomalous(x) for x in testAB])), "immune": float(np.mean([immAB.is_anomalous(x) for x in testAB]))}
# an attack that lands *between* the modes: regime A + stealthy IR that lowers nothing but QBER…
# and a 'middle' link (50 km) under mild attack, whose gain sits between the two self modes
bim = {}
for name, pe, eve in (("50 km, IR 10 %", bb84.QKDParams(distance_km=50), bb84.InterceptResend(0.1, True)),
                      ("50 km, IR 20 %", bb84.QKDParams(distance_km=50), bb84.InterceptResend(0.2, True)),
                      ("50 km, EM 30 %", bb84.QKDParams(distance_km=50), bb84.DetectorEfficiencyMismatch(0.3, 0.5)),
                      ("46 km, IR 10 %", pA, bb84.InterceptResend(0.1, True))):
    feats = [bb84.simulate_block(pe, NB, eve, rng).features(p) for _ in range(n_att)]
    bim[name] = {"Mahalanobis": float(np.mean([mahaAB.is_anomalous(x) for x in feats])),
                 "immune": float(np.mean([immAB.is_anomalous(x) for x in feats]))}
results["bimodal_self"] = {"false_positive": fpAB, "detection": bim}
log(f"   bimodal: FP {fpAB}, det {bim}")

# =====================================================================================
# 6. DNA vault robustness
# =====================================================================================
log("fig6: DNA vault")
rng = np.random.default_rng(15)
vault = dna.DNAVault()
key = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()      # 32 kbit OTP bank
oligos = vault.encode(key)
subs = [0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
trials = 4 if Q else 20
dna_res = {}
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for copies, drop, c, ls, mk in ((1, 0.05, "C7", "-", "o"), (3, 0.10, "C0", "--", "s"), (5, 0.20, "C3", "-.", "^"), (10, 0.30, "C2", ":", "D")):
    succ = []
    for ps in subs:
        ok = 0
        for t in range(trials):
            bag = dna.synthesis_sequencing_channel(oligos, ps, drop, copies, rng)
            rec, _ = vault.decode(bag); ok += int(rec == key)
        succ.append(ok / trials)
    dna_res[f"copies={copies},drop={drop}"] = succ
    ax.plot(np.array(subs) * 100, succ, ls=ls, marker=mk, color=c, ms=9 - copies * 0.5, mfc="none", label=f"{copies} copies / strand, {drop*100:.0f} % dropout")
ax.set_xlabel("per-base substitution rate (%)"); ax.set_ylabel("P(exact key recovery)"); ax.set_ylim(-0.03, 1.03)
ax.set_title(f"{len(oligos)} oligos × {vault.oligo_length_nt} nt for a 32 kbit key; inner RS(45,35), outer RS(255,223)", fontsize=7)
ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "fig6_dna_vault.png"); plt.close(fig)
results["dna"] = {"key_bits": 8 * len(key), "oligos": len(oligos), "oligo_nt": vault.oligo_length_nt,
                  "total_nt": len(oligos) * vault.oligo_length_nt,
                  "bits_per_nt_net": 8 * len(key) / (len(oligos) * vault.oligo_length_nt),
                  "max_homopolymer": max(dna.max_homopolymer(o) for o in oligos),
                  "gc_min": min(dna.gc_content(o) for o in oligos), "gc_max": max(dna.gc_content(o) for o in oligos),
                  "substitution_rates": subs, "success": dna_res}

# =====================================================================================
# 7. end-to-end sessions
# =====================================================================================
log("sessions")
msg = ("Sarasvatī · may all beings be free from suffering · " * 4).encode()
sess = {}
mon = immune.ImmuneMonitor(seed=0).fit(cal)
for name, pe, eve, nb in (("20 km, no Eve", bb84.QKDParams(distance_km=20), None, 25 if Q else 50),
                          ("50 km, no Eve", p, None, 25 if Q else 50),
                          ("50 km, IR 20 % stealthy", p, bb84.InterceptResend(0.2, True), 10),
                          ("50 km, stealthy PNS", p, bb84.stealth_pns(p), 10),
                          ("50 km, EM 30 %", p, bb84.DetectorEfficiencyMismatch(0.3, 0.5), 10)):
    t = time.time()
    # the 50 km monitor was calibrated on `cal`; the 20 km link gets its own calibration
    m = mon if pe.distance_km == 50 else None
    r = pipeline.run_session(pe, n_blocks=nb, n_pulses=NB, eve=eve, monitor=m, calibration_blocks=n_cal // 2, seed=20, message=msg)
    sess[name] = {k: (v if not isinstance(v, np.generic) else float(v)) for k, v in r.__dict__.items()}
    sess[name]["seconds"] = time.time() - t
    log(f"   {name}: aborted={r.aborted} anomalies={r.anomalies} blocks={r.blocks} sifted={r.n_sifted} key={r.final_key_bits} rate={r.key_rate_per_pulse:.2e} vault={r.vault.get('recovered_ok')} msg={r.message_ok}")
results["sessions"] = sess
results["seconds_total"] = time.time() - T0


def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (bool, int, float, str)) or o is None: return o
    return str(o)


(RES / "results.json").write_text(json.dumps(_clean(results), indent=1, ensure_ascii=False))
log("done")
