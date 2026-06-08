"""
receiver.py — Ground-station receiver for the satellite downlink.

Front-end chain (in order):
  1. Dish antenna  — sky/antenna noise (20 K default)
  2. LO            — phase noise (-100 dBc/Hz @ 100 Hz offset)
  3. LNA           — thermal noise (input-referred) then gain (1e6 linear)

All noise powers are derived from physical temperatures / noise figures.

DSP chain (after front-end):
  RRC matched filter → optional DC blocker → AGC → optional Bipolar ADC
  → symbol sync → 16-QAM hard-decision demod
"""

import numpy as np
from scipy.signal import upfirdn, ellip, lfilter

_K  = 1.3806e-23   # Boltzmann constant (J/K)
_T0 = 290.0        # ITU reference temperature (K)


class Receiver:
    """
    Ground-station downlink receiver.

    Antenna / front-end parameters
    --------------------------------
    rx_antenna_gain_db    : Dish gain (dBi). Default 45 dBi.
    sky_noise_temp_k      : Antenna noise temperature (K). Default 20 K.
    phase_noise_dbc_hz    : LO phase noise PSD (dBc/Hz). Default -100 dBc/Hz.
    phase_noise_offset_hz : Reference offset for the phase noise spec (Hz). Default 100 Hz.
    phase_noise_bw_hz     : One-sided noise bandwidth for phase noise integration (Hz).
                            Default 2e5 Hz.
    lna_gain_linear       : LNA power gain (linear). Default 1e6 (= 60 dB).
    rx_noise_figure_db    : LNA noise figure (dB). Default 1.5 dB.

    Link budget inputs
    ------------------
    symbol_rate_hz, eirp_dbw, fspl_db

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
        rolloff: float = 0.3,
        filter_span_symbols: int = 6,
        tx_filter_span_symbols: int | None = None,
        # Antenna
        rx_antenna_gain_db: float = 45.0,
        # Antenna noise
        sky_noise_temp_k: float = 20.0,
        # LO phase noise
        phase_noise_dbc_hz: float = -100.0,
        phase_noise_offset_hz: float = 100.0,
        phase_noise_bw_hz: float = 2e5,
        # LNA
        lna_gain_linear: float = 1e6,
        rx_noise_figure_db: float = 1.5,
        # AGC
        agc_step_size: float = 0.01,
        agc_target_power_db: float = -1.0,
        agc_window: int = 256,
        agc_max_gain: float = 400.0,
        # Link budget inputs
        symbol_rate_hz: float = 1e6,
        eirp_dbw: float = 22.435,
        fspl_db: float = 195.52,
        # Optional DC Blocker (Simulink subsystem)
        dc_block: bool = False,
        sample_time: float = 0.004,
        dc_blocker_bandwidth: float = 0.0005,
        dc_blocker_order: int = 3,
        dc_blocker_passband_ripple_db: float = 0.1,
        dc_blocker_stopband_atten_db: float = 60.0,
        # Optional Bipolar ADC (Simulink subsystem)
        adc_enabled: bool = False,
        adc_bits: int = 16,
        adc_full_scale: float = 1.1,
        random_seed: int | None = None,
    ):
        self.M = modulation_order
        self.sps = samples_per_symbol
        self.rolloff = rolloff
        self.span = filter_span_symbols
        # Transmit-filter span for correct cascade group delay. Defaults to the
        # receiver's own span (matched-filter assumption) when not specified.
        self.tx_span = (
            tx_filter_span_symbols if tx_filter_span_symbols is not None
            else filter_span_symbols
        )
        self.bits_per_symbol = int(np.log2(self.M))

        self.rx_antenna_gain_db   = rx_antenna_gain_db
        self.sky_noise_temp_k     = sky_noise_temp_k
        self.phase_noise_dbc_hz   = phase_noise_dbc_hz
        self.phase_noise_offset_hz = phase_noise_offset_hz
        self.phase_noise_bw_hz    = phase_noise_bw_hz
        self.lna_gain_linear      = lna_gain_linear
        self.rx_noise_figure_db   = rx_noise_figure_db
        self.agc_step_size        = agc_step_size
        self.agc_target_power_db  = agc_target_power_db
        self.agc_window           = agc_window
        self.agc_max_gain         = agc_max_gain
        self.symbol_rate_hz       = symbol_rate_hz
        self.eirp_dbw             = eirp_dbw
        self.fspl_db              = fspl_db

        # Simulink optional DC Blocker subsystem parameters
        self.dc_block                      = dc_block
        self.sample_time                   = sample_time
        self.dc_blocker_bandwidth          = dc_blocker_bandwidth
        self.dc_blocker_order              = dc_blocker_order
        self.dc_blocker_passband_ripple_db = dc_blocker_passband_ripple_db
        self.dc_blocker_stopband_atten_db  = dc_blocker_stopband_atten_db

        # Simulink optional Bipolar ADC subsystem parameters
        self.adc_enabled    = adc_enabled
        self.adc_bits       = adc_bits
        self.adc_full_scale = adc_full_scale

        self.rng = np.random.default_rng(random_seed)

        self.h = self.design_rrc_filter()
        self._noise_budget = self._compute_noise_budget()

    # ── Noise budget ─────────────────────────────────────────────────────────

    def _compute_noise_budget(self) -> dict:
        """
        Derive per-stage noise powers and SNR from physical parameters.

          P_rx  = EIRP + G_rx - FSPL
          T_lna = T0 * (10^(NF/10) - 1)
          T_sys = T_sky + T_lna
          N     = k * T * B
          SNR   = P_rx / N_total
        """
        B = self.symbol_rate_hz

        p_rx_dbw = self.eirp_dbw + self.rx_antenna_gain_db - self.fspl_db
        p_rx_w   = 10.0 ** (p_rx_dbw / 10.0)

        n_sky_w  = _K * self.sky_noise_temp_k * B

        t_lna    = _T0 * (10.0 ** (self.rx_noise_figure_db / 10.0) - 1.0)
        n_lna_w  = _K * t_lna * B

        n_total_w = n_sky_w + n_lna_w
        t_sys     = self.sky_noise_temp_k + t_lna

        # Zero-noise case (e.g. noise temperature set to 0 K): SNR is infinite.
        def _db(p: float) -> float:
            return 10.0 * np.log10(p) if p > 0.0 else float("-inf")

        snr_db = float("inf") if n_total_w == 0.0 else 10.0 * np.log10(p_rx_w / n_total_w)

        return {
            "p_rx_dbw":    p_rx_dbw,
            "t_lna_k":     t_lna,
            "t_sys_k":     t_sys,
            "n_sky_dbw":   _db(n_sky_w),
            "n_lna_dbw":   _db(n_lna_w),
            "n_total_dbw": _db(n_total_w),
            "snr_db":      snr_db,
            "n_sky_w":     n_sky_w,
            "n_lna_w":     n_lna_w,
        }

    @property
    def snr_db(self) -> float:
        """Effective received SNR derived from the link budget (dB)."""
        return self._noise_budget["snr_db"]

    # ── Thermal noise injection ───────────────────────────────────────────────

    def _add_stage_noise(self, signal: np.ndarray, noise_power_w: float) -> np.ndarray:
        """
        Add complex circular Gaussian noise scaled to noise_power_w (watts).
        Uses the ratio noise_power_w / p_rx_w to preserve the correct SNR
        regardless of the simulation signal's absolute amplitude.
        """
        signal_power_sim = np.mean(np.abs(signal) ** 2)
        p_rx_w = 10.0 ** (self._noise_budget["p_rx_dbw"] / 10.0)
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

    # ── Phase noise ───────────────────────────────────────────────────────────

    def add_phase_noise(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply LO phase noise as sample-by-sample phase rotation.

        White-noise approximation: total rms phase = sqrt(L0 * phase_noise_bw_hz)
        where L0 = 10^(phase_noise_dbc_hz / 10) and phase_noise_bw_hz is the
        one-sided noise bandwidth.
        """
        L0_linear = 10.0 ** (self.phase_noise_dbc_hz / 10.0)
        sigma_phi = np.sqrt(L0_linear * self.phase_noise_bw_hz)
        phi = self.rng.standard_normal(len(signal)) * sigma_phi
        return signal * np.exp(1j * phi)

    # ── LNA gain ──────────────────────────────────────────────────────────────

    def apply_lna_gain(self, signal: np.ndarray) -> np.ndarray:
        """Apply LNA voltage gain = sqrt(lna_gain_linear)."""
        return signal * np.sqrt(self.lna_gain_linear)

    # ── AGC ───────────────────────────────────────────────────────────────────

    def _apply_agc(self, symbols: np.ndarray) -> np.ndarray:
        """
        Feedback AGC with an acquisition phase + log-domain (multiplicative)
        tracking. Robust to any input level — including large front-end gain
        such as the LNA's ×1000 — which a purely additive loop cannot handle.

        Parameters (all tunable via constructor):
          agc_step_size       : loop gain (fraction of the dB error applied/sample)
          agc_target_power_db : desired output power (dB)
          agc_window          : averaging window length (samples)
          agc_max_gain        : maximum linear power gain cap

        Acquisition:
          gain0 = sqrt(target_pwr / mean(|x[:window]|²))   # coarse lock
        Tracking (per sample):
          pwr_est = EMA(|y|², alpha=1/window)
          gain   *= (target_pwr / pwr_est) ** (step_size / 2)   # geometric trim
          gain    = clip(gain, 0, sqrt(max_gain))               # amplitude gain
        """
        eps          = 1e-30
        target_pwr   = 10.0 ** (self.agc_target_power_db / 10.0)
        max_amp_gain = np.sqrt(self.agc_max_gain)
        alpha        = 1.0 / self.agc_window

        # ── Acquisition: coarse gain from the first window's average power ──────
        n0   = min(self.agc_window, len(symbols))
        pwr0 = float(np.mean(np.abs(symbols[:n0]) ** 2)) + eps
        gain = float(np.clip(np.sqrt(target_pwr / pwr0), 0.0, max_amp_gain))

        # ── Tracking ──────────────────────────────────────────────────────────
        out     = np.empty_like(symbols)
        pwr_est = target_pwr   # warm-start at target to minimise the transient
        for n, x in enumerate(symbols):
            y        = gain * x
            out[n]   = y
            pwr_est  = (1.0 - alpha) * pwr_est + alpha * (y.real ** 2 + y.imag ** 2)
            gain    *= (target_pwr / (pwr_est + eps)) ** (0.5 * self.agc_step_size)
            gain     = float(np.clip(gain, 0.0, max_amp_gain))

        return out

    # ── Optional DC Blocker (Simulink subsystem) ─────────────────────────────

    def design_dc_blocker_lpf(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Elliptic IIR lowpass used to estimate the slow DC component.

        Wn is interpreted as normalized digital cutoff in scipy.signal.ellip,
        where 1.0 corresponds to the Nyquist frequency.
        """
        b, a = ellip(
            N=self.dc_blocker_order,
            rp=self.dc_blocker_passband_ripple_db,
            rs=self.dc_blocker_stopband_atten_db,
            Wn=self.dc_blocker_bandwidth,
            btype="low",
            output="ba",
        )
        return b, a

    def dc_blocker_iir(self, x: np.ndarray) -> np.ndarray:
        """Estimate slow DC offset with a lowpass IIR and subtract it."""
        if len(x) == 0:
            return x

        b, a = self.design_dc_blocker_lpf()
        dc_estimate = lfilter(b, a, x)
        return x - dc_estimate

    def optional_dc_blocker(self, x: np.ndarray) -> np.ndarray:
        """
        Simulink optional DC Blocker switch:

            if paramRFSatLink.DCBlock > 0:
                output = DCBlocker(input)
            else:
                output = input
        """
        if self.dc_block:
            return self.dc_blocker_iir(x)
        return x

    # ── Optional Bipolar ADC (Simulink subsystem) ────────────────────────────

    def bipolar_adc(self, x: np.ndarray) -> np.ndarray:
        """
        Bipolar uniform quantizer over [-adc_full_scale, +adc_full_scale].

        Complex inputs have I and Q quantized independently. Values outside
        the full-scale range are clipped before quantization.

            levels = 2 ** adc_bits
            step   = 2 * adc_full_scale / (levels - 1)
        """
        if len(x) == 0:
            return x

        levels = 2 ** self.adc_bits
        step   = 2.0 * self.adc_full_scale / (levels - 1)

        def quantize_real(a: np.ndarray) -> np.ndarray:
            a_clip = np.clip(a, -self.adc_full_scale, self.adc_full_scale)
            return np.round((a_clip + self.adc_full_scale) / step) * step - self.adc_full_scale

        if np.iscomplexobj(x):
            return quantize_real(x.real) + 1j * quantize_real(x.imag)
        return quantize_real(x)

    def optional_bipolar_adc(self, x: np.ndarray) -> np.ndarray:
        """
        Simulink optional Bipolar ADC switch:

            if paramRFSatLink.ADC ~= 0:
                output = BipolarADC(input)
            else:
                output = input
        """
        if self.adc_enabled:
            return self.bipolar_adc(x)
        return x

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

        The cascade group delay is the sum of the Tx and Rx filter delays:
          delay = (tx_span·sps)//2 + (rx_span·sps)//2
        These differ when the Tx/Rx RRC filters are mismatched, so both spans
        must be accounted for to sample at the correct symbol instants.
        """
        tx_delay = (self.tx_span * self.sps) // 2
        rx_delay = (self.span * self.sps) // 2
        total_delay = tx_delay + rx_delay
        symbols = filtered_samples[total_delay : total_delay + num_symbols * self.sps : self.sps]
        return symbols

    def qam16_demodulate(self, symbols: np.ndarray) -> np.ndarray:
        """Hard-decision nearest-neighbour 16-QAM demodulator."""
        levels = np.array([-3, -1, 1, 3]) / np.sqrt(10.0)

        def nearest(val: np.ndarray) -> np.ndarray:
            return np.argmin(np.abs(val[:, None] - levels[None, :]), axis=1)

        I_idx = nearest(np.real(symbols))
        Q_idx = nearest(np.imag(symbols))
        amp   = np.array([-3, -1, 1, 3])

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
        Full receive chain (Simulink-aligned order):
          sky noise → phase noise → LNA noise → LNA gain
          → RRC matched filter → optional DC blocker → AGC
          → optional Bipolar ADC → symbol sync → 16-QAM demodulation

        All thermal noise is added input-referred (before LNA gain) so that
        the gain amplifies signal and noise equally, preserving SNR.
        The DC blocker (when enabled) removes residual DC after the matched
        filter; the AGC then normalises power; the optional ADC quantizes
        the AGC-scaled stream before symbol decisions.

        Returns
        -------
        recovered_symbols : complex downsampled symbols (AGC-normalised)
        recovered_bits    : demodulated bit array
        """
        signal   = self.add_sky_noise(rx_samples)         # antenna thermal noise
        signal   = self.add_phase_noise(signal)           # LO phase noise
        signal   = self.add_lna_noise(signal)             # LNA noise, input-referred
        signal   = self.apply_lna_gain(signal)            # LNA gain
        filtered = self.matched_filter(signal)            # RRC √Rx filter
        filtered = self.optional_dc_blocker(filtered)     # Simulink DC Blocker subsystem
        filtered = self._apply_agc(filtered)              # AGC on filtered samples
        filtered = self.optional_bipolar_adc(filtered)    # Simulink Bipolar ADC subsystem
        symbols  = self.symbol_sync(filtered, num_symbols)
        bits     = self.qam16_demodulate(symbols)
        return symbols, bits
