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
        # HPA (Saleh / TWTA model)
        hpa_enable: bool = True,
        hpa_backoff_db: float = 30.0,       # input back-off (30 dB ≈ negligible)
        hpa_alpha_a: float = 2.1587,        # Saleh AM/AM α_a
        hpa_beta_a: float = 1.1517,         # Saleh AM/AM β_a
        hpa_alpha_phi: float = 4.0033,      # Saleh AM/PM α_φ (rad)
        hpa_beta_phi: float = 9.1040,       # Saleh AM/PM β_φ
        random_seed: int | None = None,
    ):
        self.M = modulation_order
        self.sps = samples_per_symbol
        self.rolloff = rolloff
        self.span = filter_span_symbols
        self.tx_power_dbw = tx_power_dbw
        self.tx_antenna_gain_db = tx_antenna_gain_db
        self.hpa_enable = hpa_enable
        self.hpa_backoff_db = hpa_backoff_db
        self.hpa_alpha_a = hpa_alpha_a
        self.hpa_beta_a = hpa_beta_a
        self.hpa_alpha_phi = hpa_alpha_phi
        self.hpa_beta_phi = hpa_beta_phi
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

    def apply_hpa(self, signal: np.ndarray) -> np.ndarray:
        """
        High-power-amplifier nonlinearity (Saleh / TWTA model).

        AM/AM : A(r)   = α_a·r / (1 + β_a·r²)
        AM/PM : Φ(r)   = α_φ·r² / (1 + β_φ·r²)        [rad]

        The input back-off (IBO) sets how hard the amplifier is driven. The Saleh
        AM/AM saturates at input amplitude r_sat = 1/√β_a (input power 1/β_a), so
        the signal is scaled so its average input power sits IBO dB below that:

            P_in,avg = (1/β_a) · 10^(-IBO/10)

        At 30 dB back-off the signal is far below saturation → negligible AM/AM and
        AM/PM. The output is renormalised to the input's average power so only the
        distortion *shape* (not absolute level) propagates downstream.
        """
        if not self.hpa_enable:
            return signal

        p_in = np.mean(np.abs(signal) ** 2)
        if p_in == 0.0:
            return signal

        x = signal / np.sqrt(p_in)                       # unit average power
        p_sat_in = 1.0 / self.hpa_beta_a                 # saturation input power
        scale_in = np.sqrt(p_sat_in * 10.0 ** (-self.hpa_backoff_db / 10.0))
        x = x * scale_in                                 # set operating point

        r = np.abs(x)
        amp = self.hpa_alpha_a * r / (1.0 + self.hpa_beta_a * r ** 2)
        phi = self.hpa_alpha_phi * r ** 2 / (1.0 + self.hpa_beta_phi * r ** 2)
        y = amp * np.exp(1j * (np.angle(x) + phi))

        p_out = np.mean(np.abs(y) ** 2)
        if p_out > 0.0:
            y = y / np.sqrt(p_out) * np.sqrt(p_in)       # restore original power
        return y

    def transmit(
        self, num_symbols: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns
        -------
        bits       : transmitted bits
        symbols    : normalized complex 16-QAM symbols
        tx_samples : pulse-shaped + HPA-amplified baseband waveform
        """
        num_bits = num_symbols * self.bits_per_symbol
        bits = self.generate_bits(num_bits)
        symbols = self.qam16_modulate(bits)
        tx_samples = self.pulse_shape(symbols)
        tx_samples = self.apply_hpa(tx_samples)
        return bits, symbols, tx_samples
