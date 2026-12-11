#!/usr/bin/env python3
"""Replay Lab 4 without a radio. Requires GNU Radio, NumPy, SciPy and Matplotlib.

python lab04_report_analysis.py CAPTURE_DIR OUTPUT_DIR

The recorder taps the Pluto before receive processing. The four tagged captures
use their recorded sps and roll-off. The early strong capture uses the team's
confirmed 4 sps and the nominal alpha and span of the baseline setup.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import gr
from gnuradio.filter import firdes
from scipy import integrate, ndimage, signal


def rrc(fs, sps, alpha, span, gain=1):
    return np.asarray(firdes.root_raised_cosine(gain, fs, fs / sps, alpha, span * sps + 1))


def eye_meter(x, sps):
    """Same extrema, phase and 0.05 width threshold as the session block."""
    data = x[:len(x) // (500 * sps) * (500 * sps)].reshape(-1, 500, sps)
    if not len(data):
        raise ValueError("An eye measurement needs at least 500 symbols")
    level = np.max(np.mean(np.abs(data), axis=1), axis=1) + 1e-12
    hi = np.min(np.where(data > 0, data, np.inf), axis=1)
    lo = np.max(np.where(data < 0, data, -np.inf), axis=1)
    opening = (hi - lo) / (2 * level[:, None])
    opening = np.where(np.isfinite(opening), np.maximum(opening, 0), 0)
    maxima = opening.max(axis=1)
    phases = opening.argmax(axis=1)
    return {
        "opening": float(np.median(maxima)),
        "opening_p10": float(np.quantile(maxima, .1)),
        "opening_p90": float(np.quantile(maxima, .9)),
        "width_ts": float(np.median(np.mean(opening > .05, axis=1))),
        "sample_phase": int(np.bincount(phases, minlength=sps).argmax()),
        "blocks": len(data),
    }


def crossings(f, p, left, right, level):
    """Interpolate threshold crossings around the main contiguous lobe."""
    centre = int(np.argmin(np.abs(f)))
    peak = left + int(np.argmax(p[left:right]))
    peak = centre if p[centre] >= level else peak
    low = np.flatnonzero(p[:peak] < level)[-1]
    high = peak + np.flatnonzero(p[peak:] < level)[0]
    a = np.interp(level, p[low:low + 2], f[low:low + 2])
    b = np.interp(level, p[high - 1:high + 1][::-1], f[high - 1:high + 1][::-1])
    return float(b - a)


def spectrum(x, fs):
    f, p = signal.welch(x, fs, window="hann", nperseg=8192, noverlap=4096,
                        return_onesided=False, detrend=False, scaling="density")
    f, p = np.fft.fftshift(f), np.fft.fftshift(p).astype("float64")
    f_khz = f / 1e3
    smooth = ndimage.uniform_filter1d(p, 9)
    band = np.abs(f) < 30e3
    floor = float(np.mean(p[(np.abs(f) >= 160e3) & (np.abs(f) <= 400e3)]))
    peak = smooth[band].max()
    def obw(power):
        cdf = integrate.cumulative_trapezoid(power, f_khz, initial=0)
        lo, hi = np.interp(np.array([.005, .995]) * cdf[-1], cdf, f_khz)
        return float(hi - lo)
    return f_khz, p, {
        "obw99_khz": obw(p),
        "obw99_floor_subtracted_khz": obw(np.maximum(p - floor, 0)),
        "bw20_khz": crossings(f_khz, smooth, np.flatnonzero(band)[0],
                              np.flatnonzero(band)[-1] + 1, peak * .01),
        "floor_dbfs_per_hz": float(10 * np.log10(floor)),
        "floor_fraction": float(floor * fs / np.trapezoid(p, f)),
    }


def simulate(sps, alpha, span, bits, fs, demo=False):
    tx = signal.upfirdn(rrc(fs, sps, alpha, span, sps), bits, up=sps)
    rx = signal.lfilter(rrc(fs, sps, alpha, span), [1], tx)
    discard = 40 * sps
    blocks = tx[discard:discard + 10 * 100_000].reshape(10, 100_000)
    papr = 10 * np.log10(np.max(np.max(blocks**2, axis=1) / np.mean(blocks**2, axis=1)))
    window = rx[discard:discard + 20_000 * sps]
    metrics = eye_meter(window, sps)
    if demo:
        metrics["traces"] = eye_traces(window, sps, metrics["sample_phase"], 40).round(4).tolist()
    return metrics, float(papr)


def eye_traces(values, sps, best, count):
    norm = np.mean(np.abs(values[best::sps]))
    return np.asarray([values[i:i + 2*sps + 1] / norm for i in
                       range(best, best + count*sps, sps)])


def replay(x, h, sps):
    take = np.asarray(x[4096:4096 + 220_000], dtype="complex128")
    take -= take.mean()
    phase = .5 * np.angle(np.mean(take**2))
    rotated = take * np.exp(-1j * phase)
    eye = {"bypass": rotated.real[1024:],
           "matched": signal.lfilter(h, [1], rotated).real[1024:]}
    return eye, {k: eye_meter(v, sps) for k, v in eye.items()}, float(np.rad2deg(phase))


def save_figures(destination, rows, spectra, eyes, sim_span, observed):
    for theme in ("light", "dark"):
        suffix = "" if theme == "light" else "_dark"
        with plt.style.context("default" if theme == "light" else "dark_background"):
            navy, cyan, gold, green = ("#165fb5", "#0b819a", "#b25200", "#178363") if not suffix else (
                "#78abff", "#59d9ff", "#ffaa62", "#6fdfb0")
            colors = (navy, cyan, gold, green)

            def save(fig, name):
                fig.savefig(destination / f"{name}{suffix}.png", dpi=155, bbox_inches="tight")
                plt.close(fig)

            fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
            for row, color in zip(rows, colors):
                f, p = spectra[row["alpha"]]
                ax.plot(f, 10 * np.log10(p / p.max()), label=f'α = {row["alpha"]:g}', color=color)
            ax.axhline(-20, color="grey", linestyle="--", linewidth=1)
            ax.set(xlim=(-160, 160), ylim=(-65, 2), xlabel="Baseband frequency (kHz)",
                   ylabel="Power spectral density (dB rel. peak)")
            ax.legend()
            ax.grid(alpha=.22)
            save(fig, "spectrum")

            alphas = [row["alpha"] for row in rows]
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            for ax, key, label, style in (
                (axes[0], "theory_khz", "Theoretical support at actual rate", "o--"),
                (axes[0], "obw99_khz", "99% of total recorded power", "s-"),
                (axes[0], "obw99_floor_subtracted_khz", "99% after noise-floor estimate", "^-"),
                (axes[1], "papr_live_db", "TX meter (session)", "o-"),
                (axes[1], "papr_sim_db", "TX model (same rate)", "s--"),
            ):
                ax.plot(alphas, [r[key] for r in rows], style, label=label)
            axes[0].plot(alphas, [r["bw20_live_khz"] for r in rows], "d:", label="−20 dB (session)")
            axes[1].axhline(3, color=gold, linestyle=":", label="3 dB headroom")
            axes[1].axhline(0, color="grey", linestyle=":", label="Rectangular BPSK")
            for ax, ylabel in zip(axes, ("Two-sided bandwidth (kHz)", "PAPR (dB)")):
                ax.set(xlabel="Roll-off α", ylabel=ylabel, xticks=alphas)
                ax.legend(fontsize=8)
                ax.grid(alpha=.22)
            save(fig, "rolloff")

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
            for ax, key, title in zip(axes, ("bypass", "matched"), ("RX bypass", "RX matched RRC")):
                traces = eyes[key]
                for trace in traces:
                    ax.plot(np.linspace(0, 2, trace.size), trace, color=cyan, alpha=.12)
                ax.axvline(1, color=gold, linestyle="--", linewidth=1)
                ax.set(xlabel="Time (symbol periods)", title=title, xlim=(0, 2))
                ax.grid(alpha=.2)
            axes[0].set_ylabel("In-phase amplitude (normalized)")
            save(fig, "replayed-eye")

            fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
            for alpha, color in ((.2, navy), (.35, gold)):
                data = [r for r in sim_span if r["alpha"] == alpha]
                axes[0].plot([r["span"] for r in data], [r["opening"] for r in data], "o-", color=color,
                             label=f"α = {alpha:g}, fixed 10 sps")
                live = observed["span"][str(alpha)]
                axes[1].plot(observed["span"]["settings"], live["offset_db"], "s-", color=color,
                             label=f"α = {alpha:g}, worksheet")
                axes[1].plot([r["span"] for r in data], [r["offset_db"] for r in data], "--", color=color,
                             label=f"α = {alpha:g}, model")
                axes[2].plot(observed["span"]["settings"], live["opening_at_labeled_sps"], "s-",
                             color=color, label=f"α = {alpha:g}, screenshots")
            axes[0].axhline(.9, color="grey", linestyle=":")
            axes[0].set(xlabel="Filter span (symbols)", ylabel="Eye opening", title="Controlled simulation")
            axes[1].set(xlabel="Span (model), column (worksheet)", ylabel="Level at ±100 kHz (dB rel. passband)",
                        title="Model and worksheet")
            axes[2].set(xlabel="Samples per symbol", ylabel="Eye opening", title="Hardware rate sweep")
            for ax in axes:
                ax.legend(fontsize=8)
                ax.grid(alpha=.22)
            save(fig, "span")

            fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
            for span, color in ((2, gold), (12, navy)):
                taps = rrc(1e6, 10, .35, span)
                freq, response = signal.freqz(taps, worN=16384, whole=True, fs=1e6)
                freq = np.fft.fftshift(np.where(freq >= 500e3, freq - 1e6, freq)) / 1e3
                p = np.fft.fftshift(20 * np.log10(np.maximum(np.abs(response / response[0]), 1e-8)))
                ax.plot(freq, p, color=color, label=f"Span {span} symbols")
            for offset in (-100, 100):
                ax.axvline(offset, color="grey", linestyle=":", linewidth=1)
            ax.set(xlim=(-160, 160), ylim=(-85, 2), xlabel="Baseband frequency (kHz)",
                   ylabel="Modeled TX PSD (dB rel. DC)")
            ax.legend()
            ax.grid(alpha=.22)
            save(fig, "span-spectrum")

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            for key, label, color in (("opening_live", "Session, Eye Meter", navy),
                                      ("opening_replay", "Raw I/Q replay", cyan),
                                      ("opening_sim", "Noise-free model, 11 sps", gold)):
                axes[0].plot(alphas, [r[key] for r in rows], "o-", label=label, color=color)
            axes[0].set(xlabel="Roll-off α", ylabel="Eye opening", xticks=alphas)
            for key, label, color in (("matched", "Matched RRC", cyan), ("bypass", "Bypassed", gold)):
                readings = [r for r in observed["attenuation"] if r[key] is not None]
                axes[1].plot([r["atten_db"] for r in readings], [r[key] for r in readings], "o-",
                             label=label, color=color)
            axes[1].axhline(.5, linestyle=":", color="grey")
            axes[1].set(xlabel="Logged TX attenuation (dB)", ylabel="Eye opening", ylim=(0, 1))
            for ax in axes:
                ax.legend(fontsize=8)
                ax.grid(alpha=.22)
            save(fig, "eye-comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    observed = json.loads(Path(__file__).with_name("lab04_measurements.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261206)
    bits = rng.choice([-1., 1.], size=261_000)
    inventory, rows, spectra, sim_span = [], [], {}, []
    traces, baseline = {}, None
    for path in sorted(args.captures.glob("*.cf32")):
        match = re.fullmatch(r".+_lab05_(\d+)_(\d+)_([\d.]+)_(\d{8}T\d{6})(.*)\.cf32", path.name)
        if not match:
            raise ValueError(f"Unrecognized capture name: {path.name}")
        fc, fs, gain, stamp, tag = match.groups()
        fs = int(fs)
        if path.stat().st_size % 8:
            raise ValueError(f"Partial complex64 sample: {path.name}")
        x = np.memmap(path, dtype="<c8", mode="r")
        power = float(np.mean(np.abs(x)**2, dtype="float64"))
        with path.open("rb") as capture:
            digest = hashlib.file_digest(capture, "sha256").hexdigest()
        record = {"name": path.name, "fc_hz": int(fc), "fs_hz": fs, "gain_db": float(gain),
                  "timestamp_local": stamp, "samples": len(x), "duration_s": len(x) / fs,
                  "rms_dbfs": float(10 * np.log10(power)), "sha256": digest}
        inventory.append(record)
        label = re.search(r"alpha=?([\d.]+)", tag)
        if stamp.startswith("20261206") and not label:
            record["sps"] = 4
        if stamp == "20261206T023405":
            _, _, bandwidth = spectrum(x, fs)
            h = rrc(fs, 4, .35, 11)
            _, metrics, phase = replay(x, h, 4)
            sim, _ = simulate(4, .35, 11, bits, fs)
            baseline = dict(record, **bandwidth, eyes=metrics, phase_deg=phase,
                            opening_sim=sim["opening"], width_sim_ts=sim["width_ts"])
        if not label or not re.search(r"sps=?11", tag):
            continue
        alpha, sps, span = float(label.group(1)), 11, 11
        record["sps"] = sps
        f, p, bandwidth = spectrum(x, fs)
        spectra[alpha] = (f, p)
        h = rrc(fs, sps, alpha, span)
        eye, metrics, phase = replay(x, h, sps)
        sim, papr = simulate(sps, alpha, span, bits, fs)
        row = dict(observed["rolloff"][str(alpha)], alpha=alpha, name=path.name, sps=sps,
                   theory_khz=(1 + alpha) * fs / sps / 1e3, papr_sim_db=papr,
                   opening_replay=metrics["matched"]["opening"], opening_sim=sim["opening"],
                   eyes=metrics, phase_deg=phase, actual_taps=len(h),
                   group_delay_samples=(len(h) - 1) // 2, **bandwidth)
        rows.append(row)
        if alpha == .35:
            for key, values in eye.items():
                traces[key] = eye_traces(values, sps, metrics[key]["sample_phase"], 160)
    rows.sort(key=lambda r: r["alpha"])
    if [r["alpha"] for r in rows] != [.2, .35, .5, 1.]:
        raise ValueError("Expected one tagged capture for each of α = 0.2, 0.35, 0.5 and 1.")
    demo = {}
    for alpha in (.2, .35, .5, 1.):
        for span in range(2, 13):
            demo_span = span in (2, 4, 6, 8, 11, 12)
            if alpha > .35 and not demo_span:
                continue
            eye, _ = simulate(10, alpha, span, bits, 1e6, demo=demo_span)
            if demo_span:
                demo[f"{alpha:g}/{span}"] = {"opening": eye["opening"], "width_ts": eye["width_ts"],
                                            "traces": eye.pop("traces")}
            h = rrc(1e6, 10, alpha, span)
            _, response = signal.freqz(h, worN=[0, .2 * np.pi])
            offset_db = float(20 * np.log10(abs(response[1] / response[0])))
            sim_span.append(dict(eye, alpha=alpha, span=span, taps=len(h), offset_db=offset_db))
    save_figures(args.output, rows, spectra, traces, sim_span, observed)
    result = {"gnuradio": gr.version(), "inventory": inventory, "baseline": baseline,
              "rolloff": rows, "span_sim": sim_span}
    (args.output / "report-data.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    (args.output / "eye-model.json").write_text(json.dumps(demo, separators=(",", ":"), allow_nan=False) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
