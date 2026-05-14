"""
channel.py — Satellite downlink propagation channel (complex baseband).

Models the free-space path between the satellite and the ground station.
Noise is NOT added here — each physical stage (sky, LNA) owns its noise
and adds it independently in the receiver front-end.

Impairment chain (in transmit()):
  1. Free-space path loss  — amplitude attenuation
  2. Doppler shift         — time-varying phase rotation
  3. Phase offset          — static carrier phase error
"""

import numpy as np

_C = 2.998e8   # speed of light (m/s)


class SatelliteChannel:
    """
    Free-space propagation channel for a GEO satellite downlink.

    Parameters
    ----------
    carrier_freq_hz  : RF carrier frequency (Hz). Default: 4 GHz (C-band).
    distance_m       : Slant range satellite → ground station (m).
                       Default: 35 600 km (nominal GEO).
    doppler_hz       : Doppler frequency offset (Hz). Positive = approaching.
    phase_offset_rad : Static carrier phase error (rad).
    sample_rate_hz   : Baseband sample rate = symbol_rate × sps.
                       Required when apply_doppler=True.
    apply_fspl       : Apply amplitude attenuation. Default True.
    apply_doppler    : Apply Doppler rotation. Default False.
    apply_phase_offset: Apply static phase rotation. Default False.
    """

    def __init__(
        self,
        carrier_freq_hz: float = 4e9,
        distance_m: float = 35_600e3,
        doppler_hz: float = 0.0,
        phase_offset_rad: float = 0.0,
        sample_rate_hz: float | None = None,
        apply_fspl: bool = True,
        apply_doppler: bool = False,
        apply_phase_offset: bool = False,
    ):
        self.carrier_freq_hz = carrier_freq_hz
        self.distance_m = distance_m
        self.doppler_hz = doppler_hz
        self.phase_offset_rad = phase_offset_rad
        self.sample_rate_hz = sample_rate_hz
        self.apply_fspl = apply_fspl
        self.apply_doppler = apply_doppler
        self.apply_phase_offset = apply_phase_offset

        self._fspl_db: float = self._compute_fspl_db()
        # Linear amplitude factor: 10^(-FSPL_dB/20)
        self._fspl_amplitude: float = 10.0 ** (-self._fspl_db / 20.0)

    # ── FSPL ─────────────────────────────────────────────────────────────────

    def _compute_fspl_db(self) -> float:
        """FSPL_dB = 20·log10(4π·d·fc/c)"""
        return 20.0 * np.log10(
            4.0 * np.pi * self.distance_m * self.carrier_freq_hz / _C
        )

    @property
    def fspl_db(self) -> float:
        return self._fspl_db

    def _apply_fspl(self, signal: np.ndarray) -> np.ndarray:
        """Attenuate signal amplitude by the free-space path loss factor."""
        return signal * self._fspl_amplitude

    # ── Doppler ──────────────────────────────────────────────────────────────

    def _apply_doppler(self, signal: np.ndarray) -> np.ndarray:
        """Multiply each sample n by exp(j·2π·fd·n/fs)."""
        if self.sample_rate_hz is None:
            raise ValueError("sample_rate_hz must be set to apply Doppler shift.")
        n = np.arange(len(signal))
        return signal * np.exp(1j * 2.0 * np.pi * self.doppler_hz * n / self.sample_rate_hz)

    # ── Phase offset ─────────────────────────────────────────────────────────

    def _apply_phase_offset(self, signal: np.ndarray) -> np.ndarray:
        """Static carrier phase rotation."""
        return signal * np.exp(1j * self.phase_offset_rad)

    # ── Main chain ───────────────────────────────────────────────────────────

    def transmit(self, signal: np.ndarray) -> np.ndarray:
        """
        Propagate signal through the channel: FSPL → Doppler → phase offset.
        No noise is added here; noise is the responsibility of each receiver stage.
        """
        if self.apply_fspl:
            signal = self._apply_fspl(signal)
        if self.apply_doppler:
            signal = self._apply_doppler(signal)
        if self.apply_phase_offset:
            signal = self._apply_phase_offset(signal)
        return signal
