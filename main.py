"""
main.py — GEO satellite C-band downlink simulation (16-QAM baseband).

Signal chain:
  Satellite Tx (bits → 16-QAM → RRC)
  → free-space propagation (FSPL, Doppler, phase offset)
  → Ground Rx (sky noise + LNA noise → RRC MF → downsample → AGC → demod → BER)

SNR is a *result* of the link budget, not an input.

The simulation is driven by a single SimConfig (all tunable parameters). The CLI
entry point (`python main.py`) runs the default config and saves figures; the GUI
(gui.py) builds a SimConfig from the user's inputs and displays the figures.
"""

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from transmitter import Transmitter
from channel import SatelliteChannel
from receiver import Receiver

_C = 2.998e8        # speed of light (m/s)
MAX_PLOT_SYMS = 2_000   # max symbols drawn in a constellation scatter


def dish_gain_db(diameter_m: float, freq_hz: float, efficiency: float) -> float:
    """Parabolic-dish gain (dBi): G = η·(π·D/λ)², λ = c/f."""
    wavelength = _C / freq_hz
    gain_linear = efficiency * (np.pi * diameter_m / wavelength) ** 2
    return 10.0 * np.log10(gain_linear)


# ── Configuration ──────────────────────────────────────────────────────────────
@dataclass
class SimConfig:
    """All tunable simulation parameters. Defaults are the current operating point."""

    # General
    num_symbols: int = 100_000
    num_simulations: int = 10            # independent runs averaged for each BER point
    modulation_order: int = 16

    # Transmitter
    tx_power_dbw: float = 15.0
    tx_antenna_diam_m: float = 0.4
    tx_aperture_eff: float = 0.70
    samples_per_symbol: int = 4          # Tx interpolation = Rx decimation factor
    tx_rolloff: float = 0.3
    tx_filter_span: int = 6
    symbol_rate_hz: float = 1e6
    hpa_enable: bool = True               # Saleh/TWTA high-power amplifier
    hpa_backoff_db: float = 30.0          # input back-off (30 dB ≈ negligible)

    # Channel
    carrier_freq_hz: float = 4e9
    distance_m: float = 35_600e3
    doppler_hz: float = 0.0
    phase_offset_rad: float = 0.0
    apply_fspl: bool = True
    apply_doppler: bool = False
    apply_phase: bool = False

    # Receiver
    rx_antenna_diam_m: float = 0.4
    rx_aperture_eff: float = 0.70
    sky_noise_temp_k: float = 290.0      # single-knob system noise temperature
    rx_noise_figure_db: float = 0.0
    lna_gain_linear: float = 1e6
    rx_rolloff: float = 0.3
    rx_filter_span: int = 6
    agc_target_power_db: float = 0.0     # target output power = 1 (normalized)
    agc_max_gain: float = 1e16           # ≈160 dB, enough to recover ~195 dB FSPL
    agc_step_size: float = 0.01
    agc_window: int = 256
    phase_noise_dbc_hz: float = -100.0
    phase_noise_offset_hz: float = 100.0
    phase_noise_bw_hz: float = 2e5
    # Optional DC offset impairment + DC Blocker subsystem (default: off / None)
    dc_offset: complex = 0.0              # I/Q DC offset injected before the Rx
    dc_block: bool = False                # enable DC Blocker (Simulink subsystem)
    sample_time: float = 0.004
    dc_blocker_bandwidth: float = 0.0005
    dc_blocker_order: int = 3
    dc_blocker_passband_ripple_db: float = 0.1
    dc_blocker_stopband_atten_db: float = 60.0
    # Optional Bipolar ADC subsystem (default: off)
    adc_enabled: bool = False
    adc_bits: int = 16
    adc_full_scale: float = 1.1

    def tx_antenna_gain_db(self) -> float:
        return dish_gain_db(self.tx_antenna_diam_m, self.carrier_freq_hz, self.tx_aperture_eff)

    def rx_antenna_gain_db(self) -> float:
        return dish_gain_db(self.rx_antenna_diam_m, self.carrier_freq_hz, self.rx_aperture_eff)

    def sample_rate_hz(self) -> float:
        return self.symbol_rate_hz * self.samples_per_symbol


# ── Chain ──────────────────────────────────────────────────────────────────────
def run_chain(cfg: SimConfig, noise_temp_k: float | None = None,
              seed_tx: int = 42, seed_rx: int = 7) -> dict:
    """
    Build the Tx → channel → Rx chain from a SimConfig and run one block of
    cfg.num_symbols symbols. `noise_temp_k` overrides cfg.sky_noise_temp_k (used
    by the sweep); seed_tx/seed_rx vary the data and noise realizations across
    averaged runs. Returns all intermediate signals plus BER, error/bit counts,
    and link budget.
    """
    if noise_temp_k is None:
        noise_temp_k = cfg.sky_noise_temp_k

    sample_rate = cfg.sample_rate_hz()
    tx_gain = cfg.tx_antenna_gain_db()
    rx_gain = cfg.rx_antenna_gain_db()

    tx = Transmitter(
        modulation_order=cfg.modulation_order,
        samples_per_symbol=cfg.samples_per_symbol,
        rolloff=cfg.tx_rolloff,
        filter_span_symbols=cfg.tx_filter_span,
        tx_power_dbw=cfg.tx_power_dbw,
        tx_antenna_gain_db=tx_gain,
        hpa_enable=cfg.hpa_enable,
        hpa_backoff_db=cfg.hpa_backoff_db,
        random_seed=seed_tx,
    )
    ch = SatelliteChannel(
        carrier_freq_hz=cfg.carrier_freq_hz,
        distance_m=cfg.distance_m,
        doppler_hz=cfg.doppler_hz,
        phase_offset_rad=cfg.phase_offset_rad,
        sample_rate_hz=sample_rate,
        apply_fspl=cfg.apply_fspl,
        apply_doppler=cfg.apply_doppler,
        apply_phase_offset=cfg.apply_phase,
    )
    rx = Receiver(
        modulation_order=cfg.modulation_order,
        samples_per_symbol=cfg.samples_per_symbol,
        rolloff=cfg.rx_rolloff,
        filter_span_symbols=cfg.rx_filter_span,
        tx_filter_span_symbols=cfg.tx_filter_span,   # correct cascade timing
        rx_antenna_gain_db=rx_gain,
        sky_noise_temp_k=noise_temp_k,
        rx_noise_figure_db=cfg.rx_noise_figure_db,
        lna_gain_linear=cfg.lna_gain_linear,
        phase_noise_dbc_hz=cfg.phase_noise_dbc_hz,
        phase_noise_offset_hz=cfg.phase_noise_offset_hz,
        phase_noise_bw_hz=cfg.phase_noise_bw_hz,
        agc_step_size=cfg.agc_step_size,
        agc_target_power_db=cfg.agc_target_power_db,
        agc_window=cfg.agc_window,
        agc_max_gain=cfg.agc_max_gain,
        symbol_rate_hz=cfg.symbol_rate_hz,
        eirp_dbw=tx.eirp_dbw,
        fspl_db=ch.fspl_db,
        dc_block=cfg.dc_block,
        sample_time=cfg.sample_time,
        dc_blocker_bandwidth=cfg.dc_blocker_bandwidth,
        dc_blocker_order=cfg.dc_blocker_order,
        dc_blocker_passband_ripple_db=cfg.dc_blocker_passband_ripple_db,
        dc_blocker_stopband_atten_db=cfg.dc_blocker_stopband_atten_db,
        adc_enabled=cfg.adc_enabled,
        adc_bits=cfg.adc_bits,
        adc_full_scale=cfg.adc_full_scale,
        random_seed=seed_rx,
    )

    # Transmit chain, capturing the pre-HPA waveform for the HPA constellation plot
    num_bits = cfg.num_symbols * tx.bits_per_symbol
    bits = tx.generate_bits(num_bits)
    tx_symbols = tx.qam16_modulate(bits)
    tx_pre_hpa = tx.pulse_shape(tx_symbols)
    tx_samples = tx.apply_hpa(tx_pre_hpa)

    rx_samples = ch.transmit(tx_samples)
    if cfg.dc_offset:
        rx_samples = rx_samples + cfg.dc_offset   # I/Q DC offset impairment
    rx_symbols, rx_bits = rx.receive(rx_samples, cfg.num_symbols)
    n = min(len(bits), len(rx_bits))
    n_errors = int(np.sum(bits[:n] != rx_bits[:n]))
    n_bits = n
    ber = n_errors / n_bits if n_bits else float("nan")

    return {
        "n_errors": n_errors,
        "n_bits": n_bits,
        "tx_pre_hpa": tx_pre_hpa,
        "cfg": cfg,
        "noise_temp_k": noise_temp_k,
        "sample_rate_hz": sample_rate,
        "tx_gain_db": tx_gain,
        "rx_gain_db": rx_gain,
        "tx": tx, "ch": ch, "rx": rx,
        "bits": bits, "tx_symbols": tx_symbols, "tx_samples": tx_samples,
        "rx_samples": rx_samples, "rx_symbols": rx_symbols, "rx_bits": rx_bits,
        "ber": ber, "snr_db": rx.snr_db, "nb": rx._noise_budget,
    }


def simulate(cfg: SimConfig, noise_temp_k: float | None = None) -> dict:
    """
    Run cfg.num_simulations independent realizations (different data/noise seeds)
    and aggregate the BER over all of them — total errors / total bits — for a
    statistically reliable estimate of small BERs. Returns the last run's result
    dict with the aggregate BER and cumulative error/bit counts substituted in
    (its signals are kept for the constellation/spectrum plots).
    """
    n_sims = max(1, int(cfg.num_simulations))
    total_err = 0
    total_bits = 0
    last = None
    for i in range(n_sims):
        res = run_chain(cfg, noise_temp_k, seed_tx=42 + i, seed_rx=7 + i)
        total_err += res["n_errors"]
        total_bits += res["n_bits"]
        last = res
    last["n_errors"] = total_err
    last["n_bits"] = total_bits
    last["num_simulations"] = n_sims
    last["ber"] = total_err / total_bits if total_bits else float("nan")
    return last


def link_budget_str(res: dict) -> str:
    """Format the link-budget table for a run_chain result as a string."""
    cfg, nb = res["cfg"], res["nb"]
    snr = res["snr_db"]
    snr_s = "inf (noise-free)" if np.isinf(snr) else f"{snr:+.2f} dB"
    lines = [
        "=" * 48,
        "  SATELLITE DOWNLINK LINK BUDGET",
        "=" * 48,
        f"  Carrier frequency      : {cfg.carrier_freq_hz/1e9:.3f} GHz",
        f"  Slant range            : {cfg.distance_m/1e3:.0f} km",
        f"  Symbol rate            : {cfg.symbol_rate_hz/1e3:.0f} ksym/s",
        f"  Samples per symbol     : {cfg.samples_per_symbol}",
        "-" * 48,
        "  TRANSMITTER (satellite)",
        f"    Tx power             : {cfg.tx_power_dbw:+.2f} dBW",
        f"    Tx dish diameter     : {cfg.tx_antenna_diam_m:.2f} m  (eff={cfg.tx_aperture_eff:.2f})",
        f"    Tx antenna gain      : {res['tx_gain_db']:+.3f} dBi",
        f"    HPA (Saleh)          : {'on' if cfg.hpa_enable else 'off'}, backoff {cfg.hpa_backoff_db:.0f} dB",
        f"    EIRP                 : {res['tx'].eirp_dbw:+.3f} dBW",
        "-" * 48,
        "  PROPAGATION",
        f"    Free-space path loss : -{res['ch'].fspl_db:.2f} dB  (apply={cfg.apply_fspl})",
        f"    Doppler offset       : {cfg.doppler_hz:.1f} Hz  (apply={cfg.apply_doppler})",
        f"    Phase offset         : {np.degrees(cfg.phase_offset_rad):.1f} deg  (apply={cfg.apply_phase})",
        "-" * 48,
        "  RECEIVER (ground station)",
        f"    Rx dish diameter     : {cfg.rx_antenna_diam_m:.2f} m  (eff={cfg.rx_aperture_eff:.2f})",
        f"    Rx antenna gain      : {res['rx_gain_db']:+.2f} dBi",
        f"    LNA gain             : {10*np.log10(cfg.lna_gain_linear):.1f} dB",
        f"    LNA noise figure     : {cfg.rx_noise_figure_db:.1f} dB",
        f"    Received signal power : {nb['p_rx_dbw']:+.2f} dBW",
        f"    System noise temp    : {res['noise_temp_k']:.1f} K  →  {nb['n_total_dbw']:+.2f} dBW",
        "=" * 48,
        f"  Effective SNR          : {snr_s}",
        f"  Simulations averaged   : {res.get('num_simulations', 1)}"
        f"  ({res.get('n_errors', 0)} errors / {res.get('n_bits', 0)} bits)",
        f"  BER                    : {res['ber']:.2e}",
        "=" * 48,
    ]
    return "\n".join(lines)


# ── Figures ────────────────────────────────────────────────────────────────────
def _ideal_16qam() -> np.ndarray:
    """The 16 ideal Gray-16-QAM constellation points (unit average energy)."""
    lv = np.array([-3.0, -1.0, 1.0, 3.0]) / np.sqrt(10.0)
    return np.array([a + 1j * b for a in lv for b in lv])


def _symbol_points(samples: np.ndarray, sps: int, span: int, num: int) -> np.ndarray:
    """Sample a pulse-shaped waveform at the symbol instants (RRC group delay)."""
    gd = (span * sps) // 2
    return samples[gd: gd + num * sps: sps]


def _welch_db(samples: np.ndarray, fs: float):
    """Two-sided Welch PSD in dB/Hz; frequency axis in kHz."""
    nperseg = min(1024, max(64, len(samples) // 4))
    f, psd = welch(samples, fs=fs, nperseg=nperseg, return_onesided=False)
    return np.fft.fftshift(f) / 1e3, 10.0 * np.log10(np.fft.fftshift(psd) + 1e-30)


def make_spectrum_figure(res: dict):
    """One figure with the Tx and Rx power spectra (Welch PSD) side by side."""
    fs = res["sample_rate_hz"]
    f_tx, psd_tx = _welch_db(res["tx_samples"], fs)
    f_rx, psd_rx = _welch_db(res["rx_samples"], fs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Tx / Rx Power Spectrum", fontsize=13)

    axes[0].plot(f_tx, psd_tx, color="steelblue", linewidth=0.9)
    axes[0].set_title("Tx Spectrum")
    axes[1].plot(f_rx, psd_rx, color="tomato", linewidth=0.9)
    axes[1].set_title("Rx Spectrum")
    for ax in axes:
        ax.set_xlabel("Frequency (kHz)"); ax.set_ylabel("PSD (dB/Hz)")
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig


def make_constellation_figure(res: dict):
    """
    One figure: the received (end-to-end) constellation for this noise level,
    with the ideal 16-QAM reference points overlaid.
    """
    rx_symbols = res["rx_symbols"]
    n_rx = min(MAX_PLOT_SYMS, len(rx_symbols))
    snr_title = "∞" if np.isinf(res["snr_db"]) else f"{res['snr_db']:.1f} dB"

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(np.real(rx_symbols[:n_rx]), np.imag(rx_symbols[:n_rx]),
               s=8, alpha=0.4, color="tomato", label="received")
    ideal = _ideal_16qam()
    ax.scatter(np.real(ideal), np.imag(ideal), s=70, marker="+",
               color="black", linewidths=1.5, label="ideal 16-QAM")
    ax.set_title(f"Rx Constellation  |  T = {res['noise_temp_k']:.0f} K  |  "
                 f"SNR = {snr_title}  |  BER = {res['ber']:.1e}")
    ax.set_xlabel("In-phase (I)"); ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal"); ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def make_hpa_constellation_figure(res: dict, backoff_db: float = 7.0):
    """
    One figure: the RRC-filtered constellation sampled at symbol instants, with
    the signal before and after the HPA overlaid on the same axes (shows AM/AM
    compression + AM/PM rotation). The HPA output is (re)computed at backoff_db,
    so the nonlinearity is visible regardless of the link's operating back-off.
    """
    cfg = res["cfg"]
    num = min(MAX_PLOT_SYMS, cfg.num_symbols)
    sps, span = cfg.samples_per_symbol, cfg.tx_filter_span

    pre = res["tx_pre_hpa"]
    tx = res["tx"]                                  # recompute HPA at requested back-off
    saved = tx.hpa_backoff_db
    tx.hpa_backoff_db = backoff_db
    post = tx.apply_hpa(pre)
    tx.hpa_backoff_db = saved

    before = _symbol_points(pre, sps, span, num)
    after = _symbol_points(post, sps, span, num)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(np.real(before), np.imag(before), s=10, alpha=0.4,
               color="steelblue", label="before HPA (RRC filtered)")
    ax.scatter(np.real(after), np.imag(after), s=10, alpha=0.4,
               color="darkorange", label="after HPA")
    ax.set_title(f"RRC Constellation Before / After HPA  (Saleh, backoff {backoff_db:.0f} dB)")
    ax.set_xlabel("In-phase (I)"); ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal"); ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def run_sweep(cfg: SimConfig, temps_k: np.ndarray) -> dict:
    """Sweep system noise temperature; return temps, BERs and SNRs."""
    bers = np.empty(len(temps_k))
    snrs = np.empty(len(temps_k))
    for i, t in enumerate(temps_k):
        res = simulate(cfg, float(t))
        bers[i] = res["ber"]
        snrs[i] = res["snr_db"]
    return {"temps_k": np.asarray(temps_k, float), "bers": bers, "snrs": snrs}


def make_sweep_figure(sweep: dict):
    """Build (do not save) the BER vs system-noise-temperature figure."""
    temps_k, bers = sweep["temps_k"], sweep["bers"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ber_plot = np.where(bers > 0, bers, np.nan)
    ax.semilogy(temps_k, ber_plot, "o-", color="darkviolet", linewidth=1.4, markersize=5)
    ax.set_title("16-QAM Downlink: BER vs System Noise Temperature")
    ax.set_xlabel("System noise temperature (K)")
    ax.set_ylabel("Bit error rate (BER)")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    zero_mask = bers == 0
    if np.any(zero_mask):
        ymin = np.nanmin(ber_plot) if np.any(np.isfinite(ber_plot)) else 1e-5
        ax.scatter(temps_k[zero_mask], np.full(zero_mask.sum(), ymin),
                   marker="v", color="seagreen", zorder=5,
                   label="0 errors (BER below measurable floor)")
        ax.legend(loc="lower right")

    fig.tight_layout()
    return fig


# ── CLI entry point ─────────────────────────────────────────────────────────────
def main() -> None:
    cfg = SimConfig()

    # Three separate received-constellation plots, one per noise level
    last_res = None
    for temp in (0, 20, 290):
        res = simulate(cfg, float(temp))
        last_res = res
        print(link_budget_str(res))
        path = f"constellation_T{temp}K.png"
        make_constellation_figure(res).savefig(path, dpi=120)
        print(f"  saved → {path}")

    # One Tx/Rx spectrum (independent of noise level — taken before Rx noise)
    make_spectrum_figure(last_res).savefig("spectrum.png", dpi=120)
    print("  saved → spectrum.png")

    # RRC constellation before / after HPA
    make_hpa_constellation_figure(last_res).savefig("hpa_constellation.png", dpi=120)
    print("  saved → hpa_constellation.png")

    # BER vs noise temperature sweep
    sweep = run_sweep(cfg, np.arange(0, 301, 10))
    make_sweep_figure(sweep).savefig("ber_vs_noise.png", dpi=120)
    print("  saved → ber_vs_noise.png")

    plt.show()


if __name__ == "__main__":
    main()
