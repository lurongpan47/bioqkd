import numpy as np
import pytest

from bioqkd import bb84, immune, radical_pair, reconcile, amplify, dna, crypto, pipeline


def test_theory_matches_simulation():
    p = bb84.QKDParams(distance_km=20)
    th = bb84.theoretical_stats(p)
    blk = bb84.simulate_block(p, 2_000_000, rng=np.random.default_rng(0))
    assert abs(blk.gains["Q_mu"] - th["Q_mu"]) / th["Q_mu"] < 0.05
    assert abs(blk.gains["Q_nu"] - th["Q_nu"]) / th["Q_nu"] < 0.10
    assert abs(blk.qbers["E_mu"] - th["E_mu"]) < 0.005
    assert bb84.key_rate(blk.gains, blk.qbers, p) > 0


def test_decoy_bounds_are_bounds():
    p = bb84.QKDParams(distance_km=30)
    th = bb84.theoretical_stats(p)
    g = {k: th[k] for k in ("Q_mu", "Q_nu", "Q_vac")}
    e = {k: th[k] for k in ("E_mu", "E_nu", "E_vac")}
    est = bb84.decoy_estimate(g, e, p)
    assert est["Y1_L"] <= th["Y1"] * (1 + 1e-9)
    assert est["e1_U"] >= th["e1"] * (1 - 1e-9)
    fin = bb84.decoy_estimate(g, e, p, hoeffding_eps=1e-10, n_mu=10**8, n_nu=3 * 10**7)
    assert fin["Y1_L"] <= est["Y1_L"] and fin["e1_U"] >= est["e1_U"]


def test_attacks_raise_qber_or_change_gain():
    p = bb84.QKDParams()
    rng = np.random.default_rng(1)
    base = bb84.simulate_block(p, 1_000_000, rng=rng)
    ir = bb84.simulate_block(p, 1_000_000, bb84.InterceptResend(1.0, True), rng)
    assert ir.qbers["E_mu"] > 0.2                       # full intercept-resend -> 25 %
    pns = bb84.simulate_block(p, 1_000_000, bb84.stealth_pns(p), rng)
    assert abs(pns.gains["Q_mu"] - base.gains["Q_mu"]) / base.gains["Q_mu"] < 0.15
    assert pns.gains["Q_nu"] < 0.5 * base.gains["Q_nu"]  # decoy exposes PNS
    assert bb84.key_rate(pns.gains, pns.qbers, p) == 0.0


def test_immune_monitor_rejects_self_accepts_attack():
    p = bb84.QKDParams()
    rng = np.random.default_rng(2)
    cal = np.array([bb84.simulate_block(p, 500_000, rng=rng).features(p) for _ in range(80)])
    mon = immune.ImmuneMonitor(n_detectors=800, seed=0).fit(cal)
    held = [bb84.simulate_block(p, 500_000, rng=rng).features(p) for _ in range(20)]
    fp = np.mean([mon.is_anomalous(x) for x in held])
    assert fp <= 0.15
    att = [bb84.simulate_block(p, 500_000, bb84.InterceptResend(0.5, True), rng).features(p) for _ in range(10)]
    assert np.mean([mon.is_anomalous(x) for x in att]) >= 0.9
    assert mon.respond(att[0]) >= 0


def test_radical_pair_physics():
    rp = radical_pair.RadicalPairModel()
    ps0 = rp.singlet_probability(0.0, np.array([0.0]))[0]
    assert abs(ps0 - 1.0) < 1e-9                       # born in the singlet state
    ys = rp.yield_curve(np.linspace(0, 5e-3, 50))
    assert np.all((ys >= 0) & (ys <= 1))
    assert ys[-1] > ys[0]                               # low-field effect: yield rises with B
    B, phi = rp.operating_field()
    assert abs(phi - 0.5) < 0.01
    bits = radical_pair.sample_raw_bits(phi, 50_000, np.random.default_rng(0))
    t = radical_pair.randomness_tests(bits)
    assert t["p_frequency"] > 0.01 and t["p_serial"] > 0.01


def test_cascade_corrects_all_errors_and_leak_is_reasonable():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 20_000, dtype=np.uint8)
    for q in (0.01, 0.05):
        b = a ^ (rng.random(a.size) < q)
        r = reconcile.cascade(a, b, q, seed=1)
        assert r.residual_errors == 0
        assert 1.0 < r.efficiency < 1.4


def test_toeplitz_fft_matches_exact():
    rng = np.random.default_rng(4)
    x = rng.integers(0, 2, 1000, dtype=np.uint8)
    s = rng.integers(0, 2, 1000 + 63, dtype=np.uint8)
    assert np.array_equal(amplify.toeplitz_hash(x, s, 64), amplify.toeplitz_hash_exact(x, s, 64))


def test_dna_vault_roundtrip_with_errors():
    rng = np.random.default_rng(5)
    v = dna.DNAVault()
    data = rng.integers(0, 256, 3000, dtype=np.uint8).tobytes()
    oligos = v.encode(data)
    assert max(dna.max_homopolymer(o) for o in oligos) <= v.max_run
    assert all(0.4 <= dna.gc_content(o) <= 0.6 for o in oligos)
    bag = dna.synthesis_sequencing_channel(oligos, 0.01, 0.05, copies=2, rng=rng)
    rec, st = v.decode(bag)
    assert rec == data and st["outer_failures"] == 0


def test_seal_open_and_tamper():
    rng = np.random.default_rng(6)
    msg = b"bodhicitta"
    key = rng.integers(0, 2, crypto.key_bits_required(len(msg)), dtype=np.uint8)
    sealed = crypto.seal(msg, crypto.KeyStream(key))
    assert crypto.open_sealed(sealed, crypto.KeyStream(key)) == msg
    bad = crypto.SealedMessage(bytes([sealed.ciphertext[0] ^ 1]) + sealed.ciphertext[1:], sealed.tag)
    with pytest.raises(ValueError):
        crypto.open_sealed(bad, crypto.KeyStream(key))


def test_end_to_end_session_small():
    p = bb84.QKDParams(distance_km=10)
    r = pipeline.run_session(p, n_blocks=6, n_pulses=500_000, calibration_blocks=60, seed=7,
                             message=b"hello")
    assert not r.aborted and r.residual_errors == 0 and r.final_key_bits > 0
    assert r.vault.get("recovered_ok") is True and r.message_ok is True
