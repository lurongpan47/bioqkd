"""Information-theoretically secure encryption and authentication from QKD key.

* confidentiality: one-time pad (Vernam / Shannon 1949)
* integrity:       Wegman–Carter one-time MAC with a Toeplitz (2-universal) hash,
                   tag = T_k1(m) ⊕ k2,  128-bit tag  (forgery prob ≤ 2^-128)

Key budget per message of ``n`` bits:  n (pad) + (n + 127) (Toeplitz seed) + 128 (pad).
Nothing here is computational; breaking it requires breaking the QKD layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .amplify import toeplitz_hash

TAG_BITS = 128


def _to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()


def key_bits_required(n_message_bytes: int) -> int:
    n = 8 * n_message_bytes
    return n + (n + TAG_BITS - 1) + TAG_BITS


@dataclass
class SealedMessage:
    ciphertext: bytes
    tag: bytes


class KeyStream:
    """Consumes bits from a QKD key exactly once."""

    def __init__(self, key_bits: np.ndarray):
        self.key = np.asarray(key_bits, dtype=np.uint8)
        self.pos = 0

    @property
    def remaining(self) -> int:
        return self.key.size - self.pos

    def take(self, n: int) -> np.ndarray:
        if self.pos + n > self.key.size:
            raise ValueError(f"key exhausted: need {n}, have {self.remaining}")
        out = self.key[self.pos:self.pos + n]
        self.pos += n
        return out


def seal(message: bytes, ks: KeyStream) -> SealedMessage:
    m = _to_bits(message)
    n = m.size
    pad = ks.take(n)
    c = m ^ pad
    seed = ks.take(n + TAG_BITS - 1)
    tag_pad = ks.take(TAG_BITS)
    tag = toeplitz_hash(c, seed, TAG_BITS) ^ tag_pad
    return SealedMessage(ciphertext=_to_bytes(c), tag=_to_bytes(tag))


def open_sealed(sealed: SealedMessage, ks: KeyStream) -> bytes:
    c = _to_bits(sealed.ciphertext)
    n = c.size
    pad = ks.take(n)
    seed = ks.take(n + TAG_BITS - 1)
    tag_pad = ks.take(TAG_BITS)
    expected = toeplitz_hash(c, seed, TAG_BITS) ^ tag_pad
    if not np.array_equal(expected, _to_bits(sealed.tag)):
        raise ValueError("authentication failed")
    return _to_bytes(c ^ pad)
