"""BioQKD — a biologically inspired quantum key distribution framework.

Layers
------
- ``bb84``        decoy-state BB84 simulator (weak coherent pulses, loss, dark counts, Eve models)
- ``immune``      artificial-immune-system (negative/clonal selection) attack detector
- ``radical_pair`` radical-pair spin-dynamics model used as a quantum-biological entropy source
- ``reconcile``   Cascade information reconciliation
- ``amplify``     Toeplitz privacy amplification + finite-key length
- ``dna``         DNA molecular key vault (Reed–Solomon over GF(256) + constrained base mapping)
- ``crypto``      information-theoretically secure OTP + Toeplitz one-time MAC
- ``pipeline``    end-to-end: entropy → QKD → immune monitor → EC → PA → vault → encryption
"""

__version__ = "0.1.0"
