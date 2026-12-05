"""DNA molecular key vault.

Why DNA?  A QKD link produces key at kbit/s; a one-time pad that must survive for
decades (archives, diplomatic traffic, genomic data) needs an offline, electromagnetically
inert, extremely dense medium.  Synthetic DNA stores ~2 bits/nt at ~10^19 bits/cm^3 and
remains readable for centuries when encapsulated in silica (Grass et al., Angew. Chem.
54, 2552 (2015)); the key is physically absent from every network until it is sequenced.

Coding scheme (after Church, Gao & Kosuri 2012; Goldman et al. 2013; Grass et al. 2015)
----------------------------------------------------------------------------------------
* data is cut into rows of ``payload`` bytes
* **outer code**: Reed–Solomon over GF(256) *across* rows (column-wise) protects against
  oligo dropout (synthesis/sequencing failure of whole strands)
* **inner code**: Reed–Solomon over GF(256) *within* each oligo protects against
  substitution errors;  each oligo = [seed (1 B) | (index (2 B) | payload) ⊕ mask(seed) | parity]
* **constrained scrambling**: payload bytes are XORed with a pseudo-random mask seeded
  by a 1-byte scrambler seed *s* (stored in clear) chosen per oligo so that the
  final strand has no homopolymer run longer than ``max_run`` and a GC content inside
  ``gc_window`` (rejection sampling over s = 0..255, cf. Grass et al. 2015)
* **mapping**: 2 bits per nucleotide,  00→A 01→C 10→G 11→T

Limitations: insertions/deletions are not modelled (they require synchronisation
codes, see e.g. Press et al. 2020 HEDGES); primers/adapters are omitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

BASES = "ACGT"
_B2I = {b: i for i, b in enumerate(BASES)}


def bytes_to_dna(data: bytes) -> str:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    idx = bits[0::2] * 2 + bits[1::2]
    return "".join(BASES[i] for i in idx)


def dna_to_bytes(seq: str) -> bytes:
    idx = np.array([_B2I[c] for c in seq], dtype=np.uint8)
    bits = np.stack([idx >> 1, idx & 1], axis=1).ravel()
    return np.packbits(bits).tobytes()


def _mask(seed: int, length: int) -> np.ndarray:
    return np.random.default_rng(0xD4A0 + seed).integers(0, 256, length, dtype=np.uint8)


def max_homopolymer(seq: str) -> int:
    best = run = 1
    for a, b in zip(seq, seq[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / max(len(seq), 1)


@dataclass
class DNAVault:
    payload: int = 32          # payload bytes per oligo
    inner_parity: int = 10     # inner RS parity bytes per oligo (corrects 5 byte errors)
    outer_k: int = 223         # outer RS: data rows per pool
    outer_n: int = 255         # outer RS: total rows per pool (32 parity rows)
    max_run: int = 3           # longest homopolymer allowed
    gc_window: Tuple[float, float] = (0.4, 0.6)

    def __post_init__(self):
        self.inner = RSCodec(self.inner_parity)
        self.outer = RSCodec(self.outer_n - self.outer_k)

    @property
    def oligo_length_nt(self) -> int:
        return 4 * (3 + self.payload + self.inner_parity)

    # ------------------------------------------------------------------ encode
    def encode(self, data: bytes) -> List[str]:
        n_rows = -(-len(data) // self.payload)
        rows = np.zeros((n_rows, self.payload), dtype=np.uint8)
        rows.ravel()[: len(data)] = np.frombuffer(data, dtype=np.uint8)
        oligos = []
        index = 0
        for start in range(0, n_rows, self.outer_k):
            pool = rows[start:start + self.outer_k]
            k = pool.shape[0]
            # outer RS on each byte column: k data rows -> k + parity rows
            cols = [bytes(self.outer.encode(bytes(pool[:, j]))) for j in range(self.payload)]
            n_total = len(cols[0])
            encoded = np.array([list(c) for c in cols], dtype=np.uint8).T   # (n_total, payload)
            for r in range(n_total):
                oligos.append(self._make_oligo(index, encoded[r]))
                index += 1
        self._n_rows = n_rows
        self._data_len = len(data)
        return oligos

    def _make_oligo(self, index: int, row: np.ndarray) -> str:
        """Rejection-sample the scrambler seed until the strand is synthesisable."""
        best, best_run = None, 10 ** 9
        clear = np.frombuffer(index.to_bytes(2, "big") + bytes(row), dtype=np.uint8)
        for seed in range(256):
            masked = clear ^ _mask(seed, clear.size)
            raw = bytes([seed]) + bytes(masked)
            seq = bytes_to_dna(bytes(self.inner.encode(raw)))
            run = max_homopolymer(seq)
            gc = gc_content(seq)
            if run <= self.max_run and self.gc_window[0] <= gc <= self.gc_window[1]:
                return seq
            if run < best_run:
                best, best_run = seq, run
        return best      # fall back to the best found (never reached in practice)

    # ------------------------------------------------------------------ decode
    def decode(self, oligos: List[str], data_len: Optional[int] = None,
               n_rows: Optional[int] = None) -> Tuple[bytes, dict]:
        """Decode a *bag* of oligos (any order, duplicates allowed, some missing)."""
        data_len = data_len if data_len is not None else self._data_len
        n_rows = n_rows if n_rows is not None else self._n_rows
        recovered = {}
        inner_fail = 0
        for seq in oligos:
            try:
                raw = bytes(self.inner.decode(dna_to_bytes(seq))[0])
            except ReedSolomonError:
                inner_fail += 1
                continue
            seed = raw[0]
            clear = np.frombuffer(raw[1:], dtype=np.uint8) ^ _mask(seed, len(raw) - 1)
            idx = int.from_bytes(bytes(clear[:2]), "big")
            row = clear[2:]
            recovered.setdefault(idx, row)              # first good copy wins
        # outer decode pool by pool
        out = []
        index = 0
        outer_fail = 0
        for start in range(0, n_rows, self.outer_k):
            k = min(self.outer_k, n_rows - start)
            n_total = k + (self.outer_n - self.outer_k)
            pool_rows = np.zeros((n_total, self.payload), dtype=np.uint8)
            erase = []
            for r in range(n_total):
                if index + r in recovered:
                    pool_rows[r] = recovered[index + r]
                else:
                    erase.append(r)
            for j in range(self.payload):
                try:
                    col = self.outer.decode(bytes(pool_rows[:, j]), erase_pos=erase)[0]
                    out.append(np.frombuffer(bytes(col), dtype=np.uint8))
                except ReedSolomonError:
                    outer_fail += 1
                    out.append(pool_rows[:k, j])
            index += n_total
        # out holds columns per pool; reassemble rows
        pools = []
        for pi, start in enumerate(range(0, n_rows, self.outer_k)):
            k = min(self.outer_k, n_rows - start)
            cols = out[pi * self.payload:(pi + 1) * self.payload]
            pools.append(np.stack(cols, axis=1)[:k])
        data = np.concatenate(pools).ravel()[:data_len].tobytes()
        return data, {"oligos_received": len(oligos), "inner_failures": inner_fail,
                      "rows_recovered": len(recovered), "outer_failures": outer_fail}


# ---------------------------------------------------------------- error channel
def synthesis_sequencing_channel(oligos: List[str], p_sub: float = 0.01, p_drop: float = 0.05,
                                 copies: int = 1, rng: Optional[np.random.Generator] = None) -> List[str]:
    """Each oligo is synthesised ``copies`` times; every copy drops out with prob ``p_drop``
    and every base is substituted with prob ``p_sub``.  Returns the surviving bag."""
    rng = rng if rng is not None else np.random.default_rng()
    out = []
    for seq in oligos:
        for _ in range(copies):
            if rng.random() < p_drop:
                continue
            arr = np.array(list(seq))
            hit = rng.random(arr.size) < p_sub
            if hit.any():
                subs = rng.integers(1, 4, hit.sum())
                cur = np.array([_B2I[c] for c in arr[hit]])
                arr[hit] = [BASES[(c + s) % 4] for c, s in zip(cur, subs)]
            out.append("".join(arr))
    return out
