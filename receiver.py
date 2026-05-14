"""
receiver.py — Ground-station receiver for the satellite downlink.

Noise model (each stage independent):
  1. Sky / antenna noise  — cosmic + atmospheric background seen by the dish
  2. LNA thermal noise    — front-end amplifier referred to its input

Both are computed from physical noise temperatures so that the combined
noise power is determined by hardware parameters, not a hand-tuned SNR knob.

Signal processing chain:
  sky noise + LNA noise → RRC matched filter → symbol sync → 16-QAM demod
"""

import numpy as np
from scipy.signal import upfirdn

_K = 1.3806e-23   # Boltzmann constant (J/K)
_T0 = 290.0       # ITU reference temperature (K)


class Receiver:
    """
    Ground-station downlink receiver.

    Noise parameters
    ----------------
    rx_antenna_gain_db : Ground dish gain (dBi). Default 45 dBi (~3.5 m dish at 4 GHz).
    sky_noise_temp_k   : Antenna noise temperature from sky + atmosphere (K).
                         Typical clear-sky C-band GEO: 30–80 K. Default 50 K.
    rx_noise_figure_db : LNA noise figure (dB). Default 1.5 dB (good low-noise amp).
    symbol_rate_hz     : Symbol rate = noise bandwidth proxy (Hz). Default 1 Msym/s.
    eirp_dbw           : Satellite EIRP (dBW). Used to compute received signal power.
    fspl_db            : Free-space path loss (dB). Used to compute received signal power.

    DSP parameters
    --------------
    modulation_order, samples_per_symbol, rolloff, filter_span_symbols
    """

    _INV_GRAY = {-3: (0, 0), -1: (0, 1), +1: (1, 1), +3: (1, 0)}

    def __init__(
        self,
        # DSP
        modulation_order: int = 16,
        samples_per_symbol: int = 4,
        rolloff: float = 0.25,
        filter_span_symbols: int = 10,
        # Antenna
        rx_antenna_gain_db: float = 45.0,
        # Noise sources
        sky_noise_temp_k: float = 50.0,
        rx_noise_figure_db: float = 1.5,
        # Link budget inputs (set from transmitter + channel after construction)
        symbol_rate_hz: float = 1e6,
        eirp_dbw: float = 22.435,   # default = 10 dBW Tx + 12.435 dBi Tx gain
        fspl_db: float = 195.52,    # default = 4 GHz / 35 600 km
        random_seed: int | None = None,
    ):
        self.M = modulation_order
        self.sps = samples_per_symbol
        self.rolloff = rolloff
        self.span = filter_span_symbols
        self.bits_per_symbol = int(np.log2(self.M))

        self.rx_antenna_gain_db = rx_antenna_gain_db
        self.sky_noise_temp_k = sky_noise_temp_k
        self.rx_noise_figure_db = rx_noise_figure_db
        self.symbol_rate_hz = symbol_rate_hz
        self.eirp_dbw = eirp_dbw
        self.fspl_db = fspl_db
        self.rng = np.random.default_rng(random_seed)

        self.h = self.design_rrc_filter()

        # Pre-compute noise budget (logged and used in add_noise)
        self._noise_budget = self._compute_noise_budget()

    # ── Noise budget ─────────────────────────────────────────────────────────

    def _compute_noise_budget(self) -> dict:
        """
        Compute per-stage noise powers and combined SNR from physical parameters.

        Received signal power:
          P_rx [dBW] = EIRP + G_rx - FSPL

        LNA equivalent noise temperature:
          T_lna = T0 * (10^(NF/10) - 1)

        System noise temperature:
          T_sys = T_sky + T_lna

        Noise power in bandwidth B:
          N = k * T * B  →  N_dbw = 10*log10(k * T * B)

        SNR:
          SNR_db = P_rx_dbw - N_total_dbw
        """
        B = self.symbol_rate_hz

        # Received signal power
        p_rx_dbw = self.eirp_dbw + self.rx_antenna_gain_db - self.fspl_db
        p_rx_w = 10.0 ** (p_rx_dbw / 10.0)

        # Sky noise
        n_sky_w = _K * self.sky_noise_temp_k * B

        # LNA noise temperature (referred to LNA input)
        t_lna = _T0 * (10.0 ** (self.rx_noise_figure_db / 10.0) - 1.0)
        n_lna_w = _K * t_lna * B

        # Combined — independent sources add in power
        n_total_w = n_sky_w + n_lna_w
        t_sys = self.sky_noise_temp_k + t_lna

        snr_linear = p_rx_w / n_total_w
        snr_db = 10.0 * np.log10(snr_linear)

        return {
            "p_rx_dbw":    p_rx_dbw,
            "t_lna_k":     t_lna,
            "t_sys_k":     t_sys,
            "n_sky_dbw":   10.0 * np.log10(n_sky_w),
            "n_lna_dbw":   10.0 * np.log10(n_lna_w),
            "n_total_dbw": 10.0 * np.log10(n_total_w),
            "snr_db":      snr_db,
            "n_sky_w":     n_sky_w,
            "n_lna_w":     n_lna_w,
        }

    @property
    def snr_db(self) -> float:
        """Effective received SNR derived from the link budget (dB)."""
        return self._noise_budget["snr_db"]

    # ── Per-stage noise injection ─────────────────────────────────────────────

    def _add_stage_noise(self, signal: np.ndarray, noise_power_w: float) -> np.ndarray:
        """
        Add complex circular Gaussian noise with the given absolute power (watts).
        The simulation signal is normalized (unit power), so we scale noise_power_w
        relative to the measured signal power to preserve the correct SNR ratio.
        """
        signal_power_sim = np.mean(np.abs(signal) ** 2)
        p_rx_w = 10.0 ** (self._noise_budget["p_rx_dbw"] / 10.0)

        # noise_power relative to normalized signal = noise_power_w / p_rx_w * signal_power_sim
        noise_std = np.sqrt(noise_power_w / p_rx_w * signal_power_sim / 2.0)
        noise = noise_std * (
            self.rng.standard_normal(len(signal))
            + 1j * self.rng.standard_normal(len(signal))
        )
        return signal + noise

    def add_sky_noise(self, signal: np.ndarray) -> np.ndarray:
        """Inject antenna sky noise (cosmic + atmospheric background)."""
        return self._add_stage_noise(signal, self._noise_budget["n_sky_w"])

    def add_lna_noise(self, signal: np.ndarray) -> np.ndarray:
        """Inject LNA thermal noise referred to the amplifier input."""
        return self._add_stage_noise(signal, self._noise_budget["n_lna_w"])

    # ── RRC filter ───────────────────────────────────────────────────────────

    def design_rrc_filter(self) -> np.ndarray:
        """Identical RRC to transmitter so Tx * Rx = raised cosine (no ISI)."""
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

    def matched_filter(self, rx_samples: np.ndarray) -> np.ndarray:
        """Convolve received samples with the RRC matched filter."""
        return upfirdn(self.h, rx_samples, up=1)

    def symbol_sync(self, filtered_samples: np.ndarray, num_symbols: int) -> np.ndarray:
        """
        Downsample assuming perfect timing.
        Start offset = 2 × single-filter group delay to align Tx+Rx cascade peak.
        """
        filter_length = self.span * self.sps + 1
        total_delay = 2 * ((filter_length - 1) // 2)
        symbols = filtered_samples[total_delay : total_delay + num_symbols * self.sps : self.sps]
        return symbols

    def qam16_demodulate(self, symbols: np.ndarray) -> np.ndarray:
        """Hard-decision nearest-neighbour 16-QAM demodulator."""
        levels = np.array([-3, -1, 1, 3]) / np.sqrt(10.0)

        def nearest(val: np.ndarray) -> np.ndarray:
            return np.argmin(np.abs(val[:, None] - levels[None, :]), axis=1)

        I_idx = nearest(np.real(symbols))
        Q_idx = nearest(np.imag(symbols))
        amp = np.array([-3, -1, 1, 3])

        bits = np.empty(len(symbols) * 4, dtype=np.int32)
        for n in range(len(symbols)):
            bI = self._INV_GRAY[amp[I_idx[n]]]
            bQ = self._INV_GRAY[amp[Q_idx[n]]]
            bits[4 * n : 4 * n + 4] = [bI[0], bI[1], bQ[0], bQ[1]]
        return bits

    def calculate_ber(self, tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
        """BER, truncated to the shorter array."""
        if len(tx_bits) == 0 or len(rx_bits) == 0:
            return float("nan")
        n = min(len(tx_bits), len(rx_bits))
        return float(np.sum(tx_bits[:n] != rx_bits[:n])) / n

    def receive(
        self, rx_samples: np.ndarray, num_symbols: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Full receive chain:
          sky noise → LNA noise → matched filter → symbol sync → demodulation

        Returns
        -------
        recovered_symbols : complex downsampled symbols
        recovered_bits    : demodulated bit array
        """
        # Each noise stage adds its own independent contribution
        signal = self.add_sky_noise(rx_samples)
        signal = self.add_lna_noise(signal)
        filtered = self.matched_filter(signal)
        symbols = self.symbol_sync(filtered, num_symbols)
        bits = self.qam16_demodulate(symbols)
        return symbols, bits
