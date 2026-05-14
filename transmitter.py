"""
transmitter.py — Satellite 16-QAM baseband transmitter with RRC pulse shaping.

Models the satellite (space segment) side of the downlink.
"""

import numpy as np
from scipy.signal import upfirdn


class Transmitter:
    """
    Satellite transmitter: generates bits, Gray-coded 16-QAM symbols,
    RRC pulse shaping, and exposes EIRP for link-budget calculations.

    Parameters
    ----------
    tx_power_dbw       : Transmit power at the antenna port (dBW).
    tx_antenna_gain_db : Satellite dish gain (dBi).
    """

    _GRAY_MAP = {
        (0, 0): -3,
        (0, 1): -1,
        (1, 1): +1,
        (1, 0): +3,
    }

    def __init__(
        self,
        modulation_order: int = 16,
        samples_per_symbol: int = 4,
        rolloff: float = 0.25,
        filter_span_symbols: int = 10,
        tx_power_dbw: float = 10.0,        # 10 dBW = 10 W typical small-sat
        tx_antenna_gain_db: float = 12.435, # satellite dish gain (dBi)
        random_seed: int | None = None,
    ):
        self.M = modulation_order
        self.sps = samples_per_symbol
        self.rolloff = rolloff
        self.span = filter_span_symbols
        self.tx_power_dbw = tx_power_dbw
        self.tx_antenna_gain_db = tx_antenna_gain_db
        self.rng = np.random.default_rng(random_seed)

        self.bits_per_symbol = int(np.log2(self.M))
        self.h = self.design_rrc_filter()

    @property
    def eirp_dbw(self) -> float:
        """Effective Isotropic Radiated Power = Tx power + antenna gain."""
        return self.tx_power_dbw + self.tx_antenna_gain_db

    def generate_bits(self, num_bits: int) -> np.ndarray:
        """Return a random binary array of length num_bits."""
        return self.rng.integers(0, 2, size=num_bits, dtype=np.int32)

    def qam16_modulate(self, bits: np.ndarray) -> np.ndarray:
        """
        Gray-coded 16-QAM. Groups bits into quads [b0 b1 | b2 b3].
        I from b0,b1 and Q from b2,b3. Normalized to unit average symbol energy.
        """
        assert len(bits) % 4 == 0
        bits = bits.reshape(-1, 4)
        I = np.array([self._GRAY_MAP[(b[0], b[1])] for b in bits], dtype=float)
        Q = np.array([self._GRAY_MAP[(b[2], b[3])] for b in bits], dtype=float)
        return (I + 1j * Q) / np.sqrt(10.0)  # avg symbol energy = 1

    def design_rrc_filter(self) -> np.ndarray:
        """RRC FIR, length = span*sps+1, unit energy, singularities handled."""
        sps, beta = self.sps, self.rolloff
        length = self.span * sps + 1
        t = (np.arange(length) - (length - 1) / 2) / sps
        h = np.zeros(length)
        for i, ti in enumerate(t):
            if ti == 0.0:
                h[i] = 1.0 + beta * (4.0 / np.pi - 1.0)
            elif abs(ti) == 1.0 / (4.0 * beta):
                h[i] = (beta / np.sqrt(2.0)) * (
                    (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                    + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
                )
            else:
                num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(
                    np.pi * ti * (1.0 + beta)
                )
                den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
                h[i] = num / den
        h /= np.sqrt(np.sum(h**2))
        return h

    def pulse_shape(self, symbols: np.ndarray) -> np.ndarray:
        """Upsample by sps and apply RRC transmit filter."""
        return upfirdn(self.h, symbols, up=self.sps)

    def transmit(
        self, num_symbols: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns
        -------
        bits       : transmitted bits
        symbols    : normalized complex 16-QAM symbols
        tx_samples : pulse-shaped baseband waveform (unit-power normalized)
        """
        num_bits = num_symbols * self.bits_per_symbol
        bits = self.generate_bits(num_bits)
        symbols = self.qam16_modulate(bits)
        tx_samples = self.pulse_shape(symbols)
        return bits, symbols, tx_samples
