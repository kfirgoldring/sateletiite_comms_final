"""
main.py — GEO satellite C-band downlink simulation (16-QAM baseband).

Signal chain:
  Satellite Tx (bits → 16-QAM → RRC)
  → free-space propagation (FSPL, Doppler, phase offset)
  → Ground Rx (sky noise + LNA noise → RRC MF → downsample → demod → BER)

SNR is a *result* of the link budget, not an input.

Outputs (saved to the repo):
  constellation_T{temp}K.png  — constellation + spectra per noise temperature
  ber_vs_noise.png            — BER vs system noise temperature sweep
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from transmitter import Transmitter
from channel import SatelliteChannel
from receiver import Receiver

_C = 2.998e8   # speed of light (m/s)


def dish_gain_db(diameter_m: float, freq_hz: float, efficiency: float) -> float:
    """Parabolic-dish gain (dBi): G = η·(π·D/λ)², λ = c/f."""
    wavelength = _C / freq_hz
    gain_linear = efficiency * (np.pi * diameter_m / wavelength) ** 2
    return 10.0 * np.log10(gain_linear)


# ── Simulation ────────────────────────────────────────────────────────────────
NUM_SYMBOLS        = 100_000
MODULATION_ORDER   = 16
SAMPLES_PER_SYMBOL = 8         # 8 samples/symbol: Tx interpolates ×8, Rx decimates ×8
ROLLOFF            = 0.3
FILTER_SPAN        = 6
SYMBOL_RATE_HZ     = 1e6       # 1 Msym/s — noise bandwidth proxy
MAX_PLOT_SYMS      = 2_000

# ── Antenna geometry ──────────────────────────────────────────────────────────
TX_ANTENNA_DIAM_M  = 0.4       # satellite dish diameter (m)
RX_ANTENNA_DIAM_M  = 0.4       # ground-station dish diameter (m)
APERTURE_EFF       = 0.70      # aperture efficiency (typical parabolic dish)

# ── Propagation ───────────────────────────────────────────────────────────────
CARRIER_FREQ_HZ    = 4e9       # 4000 MHz downlink
DISTANCE_M         = 35_600e3  # GEO slant range (35 600 km)
DOPPLER_HZ         = 0.0       # Hz — set non-zero + APPLY_DOPPLER=True to test
PHASE_OFFSET_RAD   = 0.0       # rad — set non-zero + APPLY_PHASE=True to test
APPLY_FSPL         = True      # apply real free-space path loss as amplitude scaling
APPLY_DOPPLER      = False
APPLY_PHASE        = False

# ── Satellite (transmitter) ───────────────────────────────────────────────────
TX_POWER_DBW       = 15.0      # ≈32 W → SNR ≈ 9.2 dB @ 300 K → BER ≈ 1.1e-3
TX_ANTENNA_GAIN_DB = dish_gain_db(TX_ANTENNA_DIAM_M, CARRIER_FREQ_HZ, APERTURE_EFF)

# ── Ground station (receiver) ─────────────────────────────────────────────────
RX_ANTENNA_GAIN_DB = dish_gain_db(RX_ANTENNA_DIAM_M, CARRIER_FREQ_HZ, APERTURE_EFF)
SKY_NOISE_TEMP_K   = 290.0     # system noise temperature (single-knob model)
RX_NOISE_FIGURE_DB = 0.0       # 0 dB NF → all noise carried by the temperature knob
# AGC must recover the ~195 dB path loss (FSPL) on top of the 60 dB LNA, so the
# gain range is large; the acquisition stage sets the exact gain from measured power.
AGC_MAX_GAIN       = 1e16      # max linear power gain (≈160 dB)
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE_HZ = SYMBOL_RATE_HZ * SAMPLES_PER_SYMBOL


def run_chain(noise_temp_k: float) -> dict:
    """
    Build the Tx → channel → Rx chain for a given system noise temperature and
    run one block of NUM_SYMBOLS symbols. Returns all intermediate signals plus
    the BER and link-budget dict.
    """
    tx = Transmitter(
        modulation_order=MODULATION_ORDER,
        samples_per_symbol=SAMPLES_PER_SYMBOL,
        rolloff=ROLLOFF,
        filter_span_symbols=FILTER_SPAN,
        tx_power_dbw=TX_POWER_DBW,
        tx_antenna_gain_db=TX_ANTENNA_GAIN_DB,
        random_seed=42,
    )
    ch = SatelliteChannel(
        carrier_freq_hz=CARRIER_FREQ_HZ,
        distance_m=DISTANCE_M,
        doppler_hz=DOPPLER_HZ,
        phase_offset_rad=PHASE_OFFSET_RAD,
        sample_rate_hz=SAMPLE_RATE_HZ,
        apply_fspl=APPLY_FSPL,
        apply_doppler=APPLY_DOPPLER,
        apply_phase_offset=APPLY_PHASE,
    )
    rx = Receiver(
        modulation_order=MODULATION_ORDER,
        samples_per_symbol=SAMPLES_PER_SYMBOL,
        tx_filter_span_symbols=FILTER_SPAN,  # for correct cascade timing (Tx/Rx mismatch)
        rx_antenna_gain_db=RX_ANTENNA_GAIN_DB,
        sky_noise_temp_k=noise_temp_k,
        rx_noise_figure_db=RX_NOISE_FIGURE_DB,
        agc_max_gain=AGC_MAX_GAIN,
        symbol_rate_hz=SYMBOL_RATE_HZ,
        eirp_dbw=tx.eirp_dbw,      # link budget wired from transmitter
        fspl_db=ch.fspl_db,        # link budget wired from channel
        random_seed=7,
    )

    bits, tx_symbols, tx_samples = tx.transmit(NUM_SYMBOLS)
    rx_samples = ch.transmit(tx_samples)
    rx_symbols, rx_bits = rx.receive(rx_samples, NUM_SYMBOLS)
    ber = rx.calculate_ber(bits, rx_bits)

    return {
        "noise_temp_k": noise_temp_k,
        "tx": tx, "ch": ch, "rx": rx,
        "bits": bits, "tx_symbols": tx_symbols, "tx_samples": tx_samples,
        "rx_samples": rx_samples, "rx_symbols": rx_symbols, "rx_bits": rx_bits,
        "ber": ber, "snr_db": rx.snr_db, "nb": rx._noise_budget,
    }


def print_link_budget(res: dict) -> None:
    """Print the link-budget table for one run_chain result."""
    nb = res["nb"]
    print("=" * 48)
    print("  SATELLITE DOWNLINK LINK BUDGET")
    print("=" * 48)
    print(f"  Carrier frequency      : {CARRIER_FREQ_HZ/1e9:.2f} GHz")
    print(f"  Slant range            : {DISTANCE_M/1e3:.0f} km")
    print(f"  Symbol rate            : {SYMBOL_RATE_HZ/1e3:.0f} ksym/s")
    print("-" * 48)
    print("  TRANSMITTER (satellite)")
    print(f"    Tx power             : {TX_POWER_DBW:+.2f} dBW")
    print(f"    Tx dish diameter     : {TX_ANTENNA_DIAM_M:.2f} m  (eff={APERTURE_EFF:.2f})")
    print(f"    Tx antenna gain      : {TX_ANTENNA_GAIN_DB:+.3f} dBi")
    print(f"    EIRP                 : {res['tx'].eirp_dbw:+.3f} dBW")
    print("-" * 48)
    print("  PROPAGATION")
    print(f"    Free-space path loss : -{res['ch'].fspl_db:.2f} dB")
    print(f"    Doppler offset       : {DOPPLER_HZ:.1f} Hz  (apply={APPLY_DOPPLER})")
    print(f"    Phase offset         : {np.degrees(PHASE_OFFSET_RAD):.1f} deg  (apply={APPLY_PHASE})")
    print("-" * 48)
    print("  RECEIVER (ground station)")
    print(f"    Rx dish diameter     : {RX_ANTENNA_DIAM_M:.2f} m  (eff={APERTURE_EFF:.2f})")
    print(f"    Rx antenna gain      : {RX_ANTENNA_GAIN_DB:+.2f} dBi")
    print(f"    Received signal power: {nb['p_rx_dbw']:+.2f} dBW")
    print(f"    System noise temp    : {res['noise_temp_k']:.1f} K  →  {nb['n_total_dbw']:+.2f} dBW")
    print("=" * 48)
    snr_str = "inf (noise-free)" if np.isinf(res["snr_db"]) else f"{res['snr_db']:+.2f} dB"
    print(f"  Effective SNR          : {snr_str}")
    print(f"  BER                    : {res['ber']:.2e}")
    print("=" * 48)


def plot_run(res: dict, save_path: str) -> None:
    """2×2 figure: Tx/Rx constellations (top) + Tx/Rx spectra (bottom)."""
    tx_symbols, rx_symbols = res["tx_symbols"], res["rx_symbols"]
    tx_samples, rx_samples = res["tx_samples"], res["rx_samples"]
    n_tx = min(MAX_PLOT_SYMS, len(tx_symbols))
    n_rx = min(MAX_PLOT_SYMS, len(rx_symbols))

    snr_title = "∞" if np.isinf(res["snr_db"]) else f"{res['snr_db']:.1f} dB"
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"16-QAM GEO Downlink  |  noise temperature = {res['noise_temp_k']:.0f} K  |  "
        f"SNR = {snr_title}  |  BER = {res['ber']:.1e}",
        fontsize=13,
    )

    # ── Row 0: constellations ────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.scatter(np.real(tx_symbols[:n_tx]), np.imag(tx_symbols[:n_tx]),
               s=8, alpha=0.4, color="steelblue")
    ax.set_title("Tx Constellation (satellite)")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)

    ax = axes[0, 1]
    ax.scatter(np.real(rx_symbols[:n_rx]), np.imag(rx_symbols[:n_rx]),
               s=8, alpha=0.4, color="tomato")
    ax.set_title("Rx Constellation (ground station)")
    ax.set_xlabel("In-phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.5)

    # ── Row 1: power spectra (Welch PSD of the sample streams) ───────────────
    nperseg = min(1024, len(tx_samples) // 4)

    f_tx, psd_tx = welch(tx_samples, fs=SAMPLE_RATE_HZ, nperseg=nperseg,
                         return_onesided=False)
    f_tx   = np.fft.fftshift(f_tx) / 1e3   # Hz → kHz
    psd_tx_db = 10.0 * np.log10(np.fft.fftshift(psd_tx) + 1e-30)

    ax = axes[1, 0]
    ax.plot(f_tx, psd_tx_db, color="steelblue", linewidth=0.9)
    ax.set_title("Tx Spectrum")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("PSD (dB/Hz)")
    ax.grid(True, linestyle="--", alpha=0.5)

    f_rx, psd_rx = welch(rx_samples, fs=SAMPLE_RATE_HZ, nperseg=nperseg,
                         return_onesided=False)
    f_rx   = np.fft.fftshift(f_rx) / 1e3
    psd_rx_db = 10.0 * np.log10(np.fft.fftshift(psd_rx) + 1e-30)

    ax = axes[1, 1]
    ax.plot(f_rx, psd_rx_db, color="tomato", linewidth=0.9)
    ax.set_title("Rx Spectrum")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("PSD (dB/Hz)")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"  saved → {save_path}")


def ber_vs_noise_sweep(temps_k: np.ndarray, save_path: str) -> None:
    """Sweep system noise temperature and plot BER vs temperature."""
    print("\n" + "=" * 48)
    print("  BER vs NOISE TEMPERATURE SWEEP")
    print("=" * 48)
    bers = np.empty(len(temps_k))
    snrs = np.empty(len(temps_k))
    for i, t in enumerate(temps_k):
        res = run_chain(float(t))
        bers[i] = res["ber"]
        snrs[i] = res["snr_db"]
        snr_str = "  inf" if np.isinf(res["snr_db"]) else f"{res['snr_db']:5.2f}"
        print(f"  T = {t:5.0f} K   SNR = {snr_str} dB   BER = {bers[i]:.2e}")
    print("=" * 48)

    _, ax = plt.subplots(figsize=(9, 6))
    # zero-BER points (e.g. noise-free T=0) can't appear on a log axis → mask them
    ber_plot = np.where(bers > 0, bers, np.nan)
    ax.semilogy(temps_k, ber_plot, "o-", color="darkviolet", linewidth=1.4,
                markersize=5)
    ax.set_title("16-QAM Downlink: BER vs System Noise Temperature")
    ax.set_xlabel("System noise temperature (K)")
    ax.set_ylabel("Bit error rate (BER)")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    # annotate zero-BER (error-free) points along the bottom
    zero_mask = bers == 0
    if np.any(zero_mask):
        ymin = np.nanmin(ber_plot) if np.any(np.isfinite(ber_plot)) else 1e-5
        ax.scatter(temps_k[zero_mask], np.full(zero_mask.sum(), ymin),
                   marker="v", color="seagreen", zorder=5,
                   label="0 errors (BER below measurable floor)")
        ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"  saved → {save_path}")


if __name__ == "__main__":
    # ── Per-temperature constellation + spectrum figures ─────────────────────
    for temp in (0, 20, 290):
        res = run_chain(float(temp))
        print_link_budget(res)
        plot_run(res, f"constellation_T{temp}K.png")

    # ── BER vs noise temperature sweep (0 → 300 K, step 10) ──────────────────
    ber_vs_noise_sweep(np.arange(0, 301, 10), "ber_vs_noise.png")

    plt.show()
