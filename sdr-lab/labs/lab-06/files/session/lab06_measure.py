"""Finite GNU Radio runs for the Lab 06 PCM/PWM manual.

Run in a GNU Radio 3.10 Python environment with SciPy and Matplotlib:
  python lab06_measure.py --voice voice.wav --out results

The voice input must be a mono 48 kHz WAV. The report uses the synthetic
speech WAV from the pre-lab. Comparisons use the same input and gain.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import analog, blocks, digital, filter, gr, vocoder
from gnuradio.fft import window
from scipy import signal, special
from scipy.io import wavfile


AUDIO_RATE = 48000
PCM_RATE = 8000
PWM_RATE = 480000
SPS = 8
SEED = 606031
HAMMING = window.WIN_HAMMING
BLUE, TEAL, ORANGE = "#1275be", "#138073", "#bd561e"


def collect(source, chain, sink):
    graph = gr.top_block()
    graph.connect(source, *chain, sink)
    graph.run()
    return np.asarray(sink.data())


def floats(samples, *chain):
    return collect(blocks.vector_source_f(samples.tolist(), False), chain, blocks.vector_sink_f())


def tone(frequency, rate, peak=0.9, seconds=1):
    return peak * np.sin(2 * np.pi * frequency * np.arange(round(seconds * rate)) / rate)


def ratio_db(numerator, denominator):
    return float(10 * np.log10(numerator / max(denominator, 1e-30)))


def power(samples):
    return np.mean(np.square(samples))


def sqnr(original, recovered):
    return ratio_db(power(original), power(original - recovered))


def theory(bits, peak=0.9):
    return float(6.02 * bits + 1.76 + 20 * np.log10(peak))


def quantizer(samples, bits):
    scale = 2 ** (bits - 1)
    codes = floats(samples, blocks.multiply_const_ff(scale),
                   blocks.float_to_short(), blocks.short_to_float())
    return codes, codes / scale


def lowpass(rate, cutoff, width, gain=1):
    return filter.firdes.low_pass(gain, rate, cutoff, width, HAMMING, 6.76)


def centered_fir(x, taps):
    # The same GNU Radio FIR taps with delay removed for offline comparisons.
    return signal.fftconvolve(x, taps, mode="same")


def pcm(samples, fs, bits, aa=True):
    taps = lowpass(AUDIO_RATE, 0.45 * fs, 0.1 * fs)
    n = AUDIO_RATE // fs
    before = centered_fir(samples, taps) if aa else samples
    source = floats(before, blocks.keep_one_in_n(gr.sizeof_float, n))
    codes, quantized = quantizer(source, bits)
    held = floats(quantized, blocks.repeat(gr.sizeof_float, n))
    return source, codes, quantized, held, centered_fir(held, taps)


def fft_amp(x):
    amplitudes = np.abs(np.fft.rfft(x)) * (2 / len(x))
    amplitudes[0] /= 2
    return amplitudes


def db_peak(value):
    return 20 * np.log10(np.maximum(np.abs(value), 1e-9))


def line_amp(x, frequency, rate):
    # Each input interval below is an integer number of tone cycles.
    return float(abs(np.mean(x * np.exp(-2j * np.pi * frequency * np.arange(len(x)) / rate))) * 2)


def save_fig(out, name, fig):
    for ax in fig.axes:
        ax.grid(alpha=0.2)
    fig.savefig(out / "plots" / (name + ".png"), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def audio(out, name, samples, gain=0.35):
    as_pcm16 = np.rint(32767 * np.clip(gain * samples, -1, 1)).astype(np.int16)
    wavfile.write(out / "audio" / (name + ".wav"), AUDIO_RATE, as_pcm16)


def dc_and_levels(out, captures):
    dc = np.linspace(-1, 1, 2001)
    dc_rows, level_rows = [], []
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 5.2), sharex=True, layout="constrained")
    tone_full = tone(997, AUDIO_RATE, seconds=2)
    for ax, bits in zip(axes, (8, 3, 1)):
        x, code, _, held, restored = pcm(tone_full, PCM_RATE, bits)
        level_rows.append({"bits": bits, "levels": sorted(set(held[4800:-4800].tolist()))})
        audio(out, f"tone-{bits}bit", restored)
        sl = slice(4800, 5040)
        t = 1000 * np.arange(240) / AUDIO_RATE
        ax.plot(t, tone_full[sl], color=BLUE, label="48 kS/s source")
        ax.step(t, held[sl], where="post", color=ORANGE, label="PCM hold")
        ax.set(ylabel=f"{bits} bit")
        captures[f"pcm_held_{bits}bit"] = held[sl]
    captures["pcm_reference"] = tone_full[sl]
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set(xlabel="Time (ms)")
    save_fig(out, "pcm-steps", fig)
    for n in (4, 8, 12, 16):
        codes, _ = quantizer(dc, n)
        jumps = np.flatnonzero(np.diff(codes)) + 1
        middle = jumps[jumps > 1000][:3]
        grid_dc = [float(round(dc[j], 3)) for j in middle]
        around = np.linspace(-0.02, 0.02, 262145)
        thresholds, _ = quantizer(around, n)
        runs = around[np.flatnonzero(np.diff(thresholds)) + 1]
        spacing = float(np.mean(np.diff(runs))) if len(runs) > 1 else None
        if spacing is None:
            around = np.linspace(-0.4, 0.4, 262145)
            thresholds, _ = quantizer(around, n)
            runs = around[np.flatnonzero(np.diff(thresholds)) + 1]
            spacing = float(np.mean(np.diff(runs)))
        capture_codes, _ = quantizer(np.array([0.0, 0.001]), n)
        dc_rows.append(dict(bits=n, predicted_step=2.0 ** (1 - n), step=spacing,
                            min_code=int(codes.min()), max_code=int(codes.max()),
                            grid_dc=grid_dc, grid_codes=codes[middle].astype(int).tolist(),
                            dc_0_to_001_code_delta=int(capture_codes[1] - capture_codes[0])))
    ends, _ = quantizer(np.array([-1., 1.]), 8)
    wire = collect(blocks.vector_source_f(ends.tolist()),
                   [blocks.float_to_char(), blocks.add_const_bb(128)], blocks.vector_sink_b())
    return dict(levels=level_rows, dc=dc_rows, wire_endpoints=wire.tolist())


def link_run(initial, bits, sigma):
    # Uses the supplied PCM link order. The eye LPF hangs off the line before the slicer.
    half = 1 << (bits - 1)
    codes, quantized = quantizer(initial, bits)
    tx = collect(blocks.vector_source_f(codes.tolist()),
                 [blocks.float_to_char(), blocks.add_const_bb(half), blocks.unpack_k_bits_bb(bits)],
                 blocks.vector_sink_b()).astype(np.uint8)
    graph = gr.top_block()
    source = blocks.vector_source_b(tx.tolist(), False)
    summer, sink = blocks.add_ff(), blocks.vector_sink_b()
    graph.connect(source, blocks.char_to_float(), blocks.add_const_ff(-0.5),
                  blocks.multiply_const_ff(2), blocks.repeat(gr.sizeof_float, SPS), (summer, 0))
    graph.connect(analog.noise_source_f(analog.GR_GAUSSIAN, sigma, SEED), (summer, 1))
    graph.connect(summer, blocks.keep_m_in_n(gr.sizeof_float, 1, SPS, SPS // 2),
                  digital.binary_slicer_fb(), sink)
    graph.run()
    rx = np.asarray(sink.data(), dtype=np.uint8)
    result = collect(blocks.vector_source_b(rx.tolist()),
                     [blocks.pack_k_bits_bb(bits), blocks.add_const_bb(256 - half),
                      blocks.char_to_float(), blocks.multiply_const_ff(1 / half)], blocks.vector_sink_f())
    flips = (tx != rx).reshape(-1, bits)
    stats = dict(bits=bits, bit_rate_hz=bits * PCM_RATE, sigma=sigma, errors=int(flips.sum()),
                 words=len(initial), bit_count=len(tx), corrupted_words=int(np.any(flips, axis=1).sum()),
                 errors_msb_first=flips.sum(axis=0).tolist(), ber=float(flips.mean()),
                 theory_ber=float(special.ndtr(-1 / sigma)) if sigma else 0,
                 decoded_sqnr_db=sqnr(initial, result), quantizer_sqnr_db=sqnr(initial, quantized),
                 identical_words=bool(np.array_equal(result, quantized)))
    flip_power = 4 * (1 - 4.0 ** -bits) / 3
    stats["theory_sqnr_with_measured_ber_db"] = ratio_db(
        power(initial), power(initial - quantized) + stats["ber"] * flip_power)
    if sigma == 0:
        assert stats["identical_words"] and stats["errors"] == 0
    return stats, tx, result


def pcm_link(out, captures):
    runs, eyes, sweep = [], [], []
    x = tone(997, PCM_RATE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for bits, color in [(4, BLUE), (8, TEAL)]:
        row, stream, recovered = link_run(x, bits, 0)
        line = np.repeat(2 * stream.astype(float) - 1, SPS)
        rate = row["bit_rate_hz"] * SPS
        frequency, psd = signal.welch(line, fs=rate, window="boxcar", nperseg=8192, noverlap=0)
        rb = row["bit_rate_hz"]
        near = (frequency >= 0.97 * rb) & (frequency <= 1.03 * rb)
        row["first_null_hz"] = float(frequency[near][np.argmin(psd[near])])
        row["first_words"] = ["".join(str(b) for b in word) for word in stream[:8 * bits].reshape(-1, bits)]
        runs.append(row)
        axes[1].plot(frequency / 1000, 10 * np.log10(np.maximum(psd / max(psd), 1e-10)),
                     color=color, alpha=0.8, label=f"{bits} bit · null at {rb / 1000:g} kHz")
        if bits == 4:
            axes[0].step(np.arange(16 * SPS) / SPS, line[:16 * SPS], where="post", color=color)
            for xi in (4, 8, 12):
                axes[0].axvline(xi, color=ORANGE, linestyle="--", lw=1)
            captures["nrz_4bit"] = line[:4096]
    axes[0].set(xlabel="Bit periods", ylabel="Line amplitude", title="First four PCM code words")
    axes[1].set(xlabel="Frequency (kHz)", ylabel="PSD relative to peak (dB)", title="Measured NRZ spectrum",
                xlim=(0, 135), ylim=(-90, 2))
    axes[1].legend(fontsize=8, loc="lower left")
    save_fig(out, "pcm-nrz", fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True, layout="constrained")
    for ax, bw in zip(axes, (100000, 32000, 20000)):
        limited = centered_fir(line, lowpass(rate, bw, bw / 4))
        idx = np.arange(30, len(stream) - 30) * SPS
        middle = limited[idx + SPS // 2]
        labels = stream[30:-30].astype(bool)
        opening = float(middle[labels].min() - middle[~labels].max())
        eyes.append(dict(cutoff_hz=bw, eye_opening=opening, opening_percent=50 * opening))
        windows = limited[idx[:150, None] + np.arange(2 * SPS + 1)]
        captures[f"eye_{bw}hz"] = windows
        ax.plot(np.arange(2 * SPS + 1) / SPS, windows.T, color=BLUE, alpha=0.15, lw=0.8)
        ax.axvline(0.5, color=ORANGE, ls="--", lw=1)
        ax.set(title=f"{bw / 1000:g} kHz · {50 * opening:.1f}%", xlabel="Bit periods",
               xticks=(0, 0.5, 1, 1.5, 2), ylim=(-1.5, 1.5))
    axes[0].set(ylabel="Line level")
    save_fig(out, "pcm-eyes", fig)
    long = np.tile(x, 16)
    for sigma in (0.25, 0.30, 0.32, 0.324, 0.35, 0.40):
        row, _, noisy = link_run(long, 8, sigma)
        sweep.append(row)
        if sigma == 0.324:
            captures["link_noisy_8bit"] = noisy[:PCM_RATE]
            reconstructed = centered_fir(np.repeat(noisy[:3 * PCM_RATE], 6),
                                          lowpass(AUDIO_RATE, 3600, 800))
            audio(out, "line-noisy-8bit", reconstructed)
    return dict(clean=runs, eyes=eyes, noise=sweep)


def g711(x, law):
    enc, dec = ((vocoder.ulaw_encode_sb(), vocoder.ulaw_decode_bs()) if law == "mu"
                else (vocoder.alaw_encode_sb(), vocoder.alaw_decode_bs()))
    source = blocks.vector_source_f(x.tolist())
    graph = gr.top_block()
    codes, result = blocks.vector_sink_b(), blocks.vector_sink_f()
    graph.connect(source, blocks.float_to_short(1, 32767), enc)
    graph.connect(enc, codes)
    graph.connect(enc, dec, blocks.short_to_float(1, 32767), result)
    graph.run()
    return np.asarray(result.data()), np.asarray(codes.data())


def speech_and_compand(out, voice, captures):
    sq_rows, comp_rows = [], []
    start = AUDIO_RATE // 5
    trim = PCM_RATE // 5
    x, _, _, _, _ = pcm(tone(997, AUDIO_RATE, seconds=2), PCM_RATE, 8)
    source = x[trim:-trim]
    speech = voice[:10 * AUDIO_RATE]
    audio(out, "speech-source", speech)
    for bits in (2, 4, 6, 8, 12, 16):
        _, y = quantizer(source, bits)
        row = dict(bits=bits, theory_db=theory(bits), full_scale_db=theory(bits, 1), tone_db=sqnr(source, y))
        if bits != 16:
            v, _, vq, _, rec = pcm(speech, PCM_RATE, bits)
            row["speech_db"] = sqnr(v[trim:-trim], vq[trim:-trim])
            row["speech_rms_dbfs"] = float(db_peak(np.sqrt(power(v[trim:-trim]))))
            row["speech_equivalent_tone_peak_dbfs"] = float(db_peak(np.sqrt(2 * power(v[trim:-trim]))))
            row["speech_model_db"] = row["full_scale_db"] + row["speech_equivalent_tone_peak_dbfs"]
            audio(out, f"speech-{bits}bit", rec)
        sq_rows.append(row)
    for level in np.arange(-65, 0.001, 0.25):
        x = tone(997, PCM_RATE, 0.999 * 10 ** (level / 20))
        _, uni = quantizer(x, 8)
        mu, _ = g711(x, "mu")
        a, _ = g711(x, "a")
        comp_rows.append(dict(level_dbfs=float(level), uniform=sqnr(x, uni), mu=sqnr(x, mu), alaw=sqnr(x, a)))
    x = tone(997, PCM_RATE, 0.999e-6)
    zero = {}
    for law in ("mu", "a"):
        y, c = g711(x, law)
        assert len(np.unique(c)) == 1
        zero[law] = dict(code=int(c[0]), signed_pcm_decoded=int(round(y[0] * 32767)))
    def crossing(key, other):
        diff = np.array([r[key] - (r[other] if isinstance(other, str) else other) for r in comp_rows])
        indices = np.flatnonzero(np.diff(np.signbit(diff)))
        points = []
        for i in indices:
            lo, hi = comp_rows[i]["level_dbfs"], comp_rows[i + 1]["level_dbfs"]
            if max(comp_rows[i][key], comp_rows[i + 1][key]) > 1:
                points.append(float(lo - diff[i] * (hi - lo) / (diff[i + 1] - diff[i])))
        return points
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), layout="constrained")
    b = [r["bits"] for r in sq_rows]
    for key, label, style, color in [("full_scale_db", "Full-scale sine", "--", ORANGE),
                                     ("theory_db", "0.9-peak sine", ":", TEAL),
                                     ("tone_db", "Measured 997 Hz", "o-", BLUE)]:
        axes[0].plot(b, [r[key] for r in sq_rows], style, color=color, label=label, ms=4)
    speech_rows = [r for r in sq_rows if "speech_db" in r]
    axes[0].plot(b[:-1], [r["speech_db"] for r in speech_rows], "s-", color="#70459c", label="Measured speech", ms=4)
    axes[0].plot(b[:-1], [r["speech_model_db"] for r in speech_rows], "--", color="#70459c", label="Speech-power model")
    axes[0].set(xlabel="Bits per sample", ylabel="SQNR (dB)", xticks=b)
    for key, label, color in [("uniform", "Uniform PCM", BLUE), ("mu", "G.711 μ-law", TEAL), ("alaw", "G.711 A-law", ORANGE)]:
        axes[1].plot([r["level_dbfs"] for r in comp_rows], [r[key] for r in comp_rows], label=label, color=color)
    axes[1].axhline(30, ls="--", color="#64748b")
    axes[1].set(xlabel="Sine peak (dBFS)", ylabel="SQNR (dB)", ylim=(-12, 53))
    for ax in axes:
        ax.legend(fontsize=7.6, loc="best")
    save_fig(out, "pcm-sqnr-compand", fig)
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.0), sharex=True, sharey=True, layout="constrained")
    freq_stats = []
    for ax, hz in zip(axes, (997, 1000)):
        x = tone(hz, PCM_RATE)
        _, q = quantizer(x, 4)
        err, output = db_peak(fft_amp(q - x)), db_peak(fft_amp(q))
        captures[f"pcm_error_{hz}hz"] = q - x
        ax.plot(np.arange(len(err)) / 1000, err, color=ORANGE, lw=0.75, label="Quantization error")
        ax.plot(np.arange(len(output)) / 1000, output, color=BLUE, alpha=0.62, lw=0.8, label="4-bit output")
        ax.set(ylabel="dBFS", title=f"{hz} Hz input")
        freq_stats.append(dict(hz=hz, sqnr_db=sqnr(x, q), bins_above_minus_65_dB=int(np.count_nonzero(err > -65))))
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set(xlabel="Frequency (kHz)", ylim=(-110, 4), xlim=(0, 4))
    save_fig(out, "pcm-997-1000", fig)
    v, _, vq, _, _ = pcm(speech, PCM_RATE, 8)
    vm, _ = g711(v, "mu")
    va, _ = g711(v, "a")
    speech_codec = {key: sqnr(v[trim:-trim], y[trim:-trim]) for key, y in (("uniform", vq), ("mu", vm), ("alaw", va))}
    return dict(sqnr=sq_rows, compand=comp_rows, zero=zero, error_spectra=freq_stats,
                thresholds_30_db={key: crossing(key, 30) for key in ("uniform", "mu", "alaw")},
                mu_uniform_crossings_dbfs=crossing("mu", "uniform"), speech_codec=speech_codec)


def aliasing(out, voice, captures):
    rows, montage = [], []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for hz, aa in [(1000, False), (2000, False), (3000, False), (5000, False),
                   (6000, False), (7000, False), (5000, True)]:
        _, _, _, _, rec = pcm(tone(hz, AUDIO_RATE, seconds=2), PCM_RATE, 16, aa)
        mid = rec[AUDIO_RATE // 2:3 * AUDIO_RATE // 2]
        amplitudes = fft_amp(mid)
        predicted = int(abs((hz + PCM_RATE / 2) % PCM_RATE - PCM_RATE / 2))
        observed = int(np.argmax(amplitudes[1:4001]) + 1)
        rows.append(dict(input_hz=hz, aa=aa, predicted_alias_hz=predicted,
                         measured_hz=observed, level_dbfs=float(db_peak(amplitudes[observed]))))
        if hz in (3000, 5000, 6000, 7000):
            envelope = np.ones(len(mid))
            edge = np.linspace(0, 1, AUDIO_RATE // 50)
            envelope[:len(edge)], envelope[-len(edge):] = edge, edge[::-1]
            montage.extend((mid * envelope, np.zeros(AUDIO_RATE // 5)))
        if hz == 5000:
            axes[0].plot(np.arange(12001) / 1000, db_peak(amplitudes[:12001]),
                         color=TEAL if aa else BLUE, alpha=0.82, label=f"AA {'on' if aa else 'off'}")
            captures[f"alias_5khz_aa_{'on' if aa else 'off'}"] = mid
    audio(out, "alias-tone-sequence", np.concatenate(montage))
    _, _, _, hold, rec = pcm(tone(1000, AUDIO_RATE, seconds=2), PCM_RATE, 16, True)
    held_spec = fft_amp(hold[AUDIO_RATE // 2:3 * AUDIO_RATE // 2])
    rec_spec = fft_amp(rec[AUDIO_RATE // 2:3 * AUDIO_RATE // 2])
    images = []
    for hz in (7000, 9000):
        discrete = lambda f: np.sinc(f / PCM_RATE) / np.sinc(f / AUDIO_RATE)
        images.append(dict(hz=hz, analog_hold_dbc=float(db_peak(np.sinc(hz / PCM_RATE) / np.sinc(1 / 8))),
                           digital_hold_dbc=float(db_peak(discrete(hz) / discrete(1000))),
                           before_dbc=float(db_peak(held_spec[hz] / held_spec[1000])),
                           after_dbc=float(db_peak(rec_spec[hz] / rec_spec[1000])),
                           filter_at_image_db=float(db_peak(rec_spec[hz] / held_spec[hz]))))
    for spec, label, color in [(held_spec, "Zero-order hold", BLUE), (rec_spec, "Reconstructed", TEAL)]:
        axes[1].plot(np.arange(16001) / 1000, db_peak(spec[:16001] / spec[1000]), color=color,
                     alpha=0.8, label=label)
    axes[0].set(xlabel="Frequency (kHz)", ylabel="Amplitude (dBFS)", title="5 kHz input → 3 kHz alias", ylim=(-130, 5))
    axes[1].set(xlabel="Frequency (kHz)", ylabel="Relative to 1 kHz (dBc)", title="Hold images at 7 and 9 kHz", ylim=(-125, 5))
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
    save_fig(out, "pcm-alias-images", fig)
    for flag in (True, False):
        _, _, _, _, rec = pcm(voice[:5 * AUDIO_RATE], 4000, 16, flag)
        audio(out, f"speech-4ksps-aa-{'on' if flag else 'off'}", rec)
    return dict(rows=rows, images=images)


def pwm_run(carrier_hz, message_hz, peak, cutoff, dc=0., rate=PWM_RATE, duration=0.8, triangle=False):
    graph = gr.top_block()
    wave = analog.GR_TRI_WAVE if triangle else analog.GR_SAW_WAVE
    carrier = analog.sig_source_f(rate, wave, carrier_hz, 2, -1, 0)
    message = analog.sig_source_f(rate, analog.GR_SIN_WAVE, message_hz, peak, dc, 0)
    compare, threshold = blocks.sub_ff(), blocks.threshold_ff(0, 0, 0)
    take = blocks.head(gr.sizeof_float, round(rate * duration))
    pulse, restored = blocks.vector_sink_f(), blocks.vector_sink_f()
    graph.connect(message, (compare, 0))
    graph.connect(carrier, (compare, 1))
    graph.connect(compare, threshold, take, pulse)
    graph.connect(take, filter.fir_filter_fff(rate // AUDIO_RATE, lowpass(rate, cutoff, 2000, 2)),
                  filter.dc_blocker_ff(1024, True), restored)
    graph.run()
    return np.asarray(pulse.data()), np.asarray(restored.data())


def sinad_metrics(y, fm):
    n = np.arange(len(y))
    angle = 2 * np.pi * fm * n / AUDIO_RATE
    basis = np.stack((np.sin(angle), np.cos(angle), np.ones_like(angle)), axis=-1)
    coeff = np.linalg.lstsq(basis, y, rcond=None)[0]
    fitted = basis @ coeff
    taps = filter.firdes.band_reject(1, AUDIO_RATE, 0.7 * fm, 1.3 * fm, 0.1 * fm + 20, HAMMING, 6.76)
    notch = centered_fir(y, taps)
    d = len(taps) // 2
    return dict(sinad_db=ratio_db(power(y - coeff[2]), power(y - fitted)),
                tone_to_residual_db=ratio_db(power(fitted - coeff[2]), power(y - fitted)),
                meter_db=ratio_db(power(y[d:-d]), power(notch[d:-d])),
                amplitude=float(np.hypot(*coeff[:2]))), fitted


def pwm(out, captures):
    period = PWM_RATE // 8000
    duty = []
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 5.2), sharex=True, layout="constrained")
    for ax, dc in zip(axes, (-0.5, 0, 0.5)):
        dc_only, _ = pwm_run(8000, 500, 0, 3000, dc, duration=0.12)
        modulated, _ = pwm_run(8000, 500, 0.4, 3000, dc, duration=0.12)
        k = PWM_RATE // 20
        steady = modulated[k:].reshape(-1, period).mean(axis=1)
        duty.append(dict(dc=dc, predicted=(1 + dc) / 2, measured=float(np.mean(dc_only[k:])),
                         modulated_mean=float(steady.mean()), min_duty=float(steady.min()), max_duty=float(steady.max())))
        t = 1000 * np.arange(2 * PWM_RATE // 500) / PWM_RATE
        ax.step(t, modulated[k:k + len(t)], where="post", color=BLUE)
        ax.set(ylabel=f"DC {dc:+g}")
    axes[-1].set(xlabel="Time (ms)")
    save_fig(out, "pwm-duty", fig)

    tests = [(16000, 500, 3000, 0.8), (8000, 500, 3000, 0.8), (4000, 500, 3000, 0.8),
             (2000, 500, 3000, 0.8), (8000, 500, 1000, 0.8), (8000, 500, 9000, 0.8),
             (8000, 2000, 3000, 0.8), (8000, 500, 3000, 1.3)]
    rows, spectrum, sag = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.0), sharex="col", layout="constrained")
    for i, (fc, fm, cutoff, peak) in enumerate(tests):
        raw, y = pwm_run(fc, fm, peak, cutoff)
        raw_steady = raw[PWM_RATE // 5:7 * PWM_RATE // 10]
        y = y[AUDIO_RATE // 5:7 * AUDIO_RATE // 10]
        stats, fitted = sinad_metrics(y, fm)
        if i in (0, 1, 2, 3):
            recovered_tone = line_amp(y, fm, AUDIO_RATE)
            switching = (fc - 3 * fm, fc - 2 * fm, fc - fm, fc, fc + fm, fc + 2 * fm)
            stats["residual_switching_dbc"] = {str(f): float(db_peak(line_amp(y, f, AUDIO_RATE) / recovered_tone))
                                               for f in switching if f > fm}
        normalized = len(raw_steady) // (PWM_RATE // fc)
        per_period = raw_steady[:normalized * (PWM_RATE // fc)].reshape(normalized, -1).mean(axis=1)
        row = dict(fc_hz=fc, fm_hz=fm, cutoff_hz=cutoff, peak=peak, mean_duty=float(raw_steady.mean()),
                   fraction_missing_pulses=float(np.mean(per_period == 0)),
                   fraction_full_pulses=float(np.mean(per_period == 1)), **stats)
        rows.append(row)
        audio(out, f"pwm-t10-{i + 1}", np.tile(y, 3))
        captures[f"pwm_t10_{i + 1}"] = y
        if i not in (1, 7):
            continue
        pos = 0 if i == 1 else 1
        m = 2 * AUDIO_RATE // fm
        t_ms = 1000 * np.arange(m) / AUDIO_RATE
        raw_count = 2 * PWM_RATE // fm
        axes[pos, 0].step(1000 * np.arange(raw_count) / PWM_RATE, raw_steady[:raw_count], where="post", color=BLUE)
        axes[pos, 1].plot(t_ms, y[:m], color=BLUE, label="Recovered")
        axes[pos, 1].plot(t_ms, fitted[:m], "--", color=ORANGE, label="Tone fit")
        axes[pos, 0].set(ylabel="Pulse level", title=f"Pulses · M = {peak}")
        axes[pos, 1].set(ylabel="PCM-scale amplitude", title=f"Recovered waveform · {stats['sinad_db']:.1f} dB")
        measured_fm = line_amp(raw_steady, fm, PWM_RATE)
        if i == 7:
            sag = [float(db_peak(line_amp(raw_steady, h * fm, PWM_RATE) / measured_fm)) for h in (2, 3, 5)]
        if i == 1:
            captures["pwm_default_pulse"] = raw_steady[:PWM_RATE // 10].astype(np.uint8)
            baseline_harmonics = [float(db_peak(line_amp(raw_steady, h * fm, PWM_RATE) / measured_fm)) for h in (2, 3, 5)]
            default_spec = fft_amp(raw_steady)
            for h, k in [(1, 0), (1, -1), (1, 1), (1, -2), (1, 2), (2, 0), (3, 0)]:
                frequency = h * fc + k * fm
                # The fixed leading edge contributes the k=0 term of the sawtooth PWM series.
                level = abs(((k == 0) - (-1) ** h * special.jv(abs(k), h * np.pi * peak)) / (h * np.pi))
                measured = line_amp(raw_steady, frequency, PWM_RATE)
                spectrum.append(dict(carrier_multiple=h, sideband_order=k, hz=frequency,
                                     predicted_peak=float(level), measured_peak=measured,
                                     predicted_dbc=float(db_peak(level / (peak / 2))),
                                     measured_dbc=float(db_peak(measured / measured_fm))))
    for ax in axes[-1]:
        ax.set(xlabel="Time (ms)")
    axes[0, 1].legend(fontsize=8, loc="lower right")
    save_fig(out, "pwm-overdrive", fig)

    fig, ax = plt.subplots(figsize=(9.4, 3.4), layout="constrained")
    f = np.arange(0, 28001, 500)
    use = db_peak(default_spec[f // 2] / default_spec[250])
    ax.stem(f[1:] / 1000, use[1:], linefmt=BLUE, markerfmt=" ", basefmt=" ", bottom=-65)
    ax.scatter([r["hz"] / 1000 for r in spectrum], [r["predicted_dbc"] for r in spectrum],
               s=36, color=ORANGE, facecolors="none", label="Bessel prediction", zorder=3)
    ax.set(xlabel="Frequency (kHz)", ylabel="Relative to 500 Hz (dBc)", title="PWM spectrum · 480 kS/s comparator",
           xlim=(0, 28), ylim=(-65, 8))
    ax.legend(fontsize=8)
    save_fig(out, "pwm-spectrum", fig)
    high_rate = []
    for fc in (8000, 16000):
        _, y = pwm_run(fc, 500, 0.8, 3000, rate=4800000, duration=0.56)
        stats, _ = sinad_metrics(y[AUDIO_RATE // 5: AUDIO_RATE // 2], 500)
        high_rate.append(dict(fc_hz=fc, rate=4800000, samples_per_period=4800000 // fc, **stats))
    return dict(duty=duty, lines=spectrum, recovery=rows, high_rate=high_rate,
                baseline_harmonics_dbc=baseline_harmonics, overload_harmonics_dbc=sag)


def challenge(out, voice):
    # Both specified configurations use a 64 kbit/s PCM payload.
    cases = [(8000, 8), (16000, 4)]
    speech = voice[:6 * AUDIO_RATE]
    all_rows = []
    fig, ax = plt.subplots(figsize=(9.4, 3.4), layout="constrained")
    for (fs, bits), color in zip(cases, (BLUE, ORANGE)):
        x, _, q, _, _ = pcm(tone(997, AUDIO_RATE, seconds=2), fs, bits)
        guard = fs // 5
        voice_in, _, voice_q, _, recovered = pcm(speech, fs, bits)
        audio(out, f"challenge-{fs // 1000}ksps-{bits}bit", recovered)
        f = np.arange(100, fs / 2, 50)
        a = []
        for hz in f:
            _, _, _, _, r = pcm(tone(hz, AUDIO_RATE, seconds=0.16), fs, bits)
            segment = r[AUDIO_RATE // 25:3 * AUDIO_RATE // 25]
            a.append(line_amp(segment, hz, AUDIO_RATE))
        levels = db_peak(np.asarray(a) / a[0])
        pass_hz = int(f[np.where(levels < -3)[0][0] - 1])
        taps = lowpass(AUDIO_RATE, 0.45 * fs, 0.1 * fs)
        _, response = signal.freqz(taps, worN=f, fs=AUDIO_RATE)
        zoh = np.sinc(f / fs) / np.sinc(f / AUDIO_RATE)
        model = db_peak(abs(response) ** 2 * zoh)
        model_cut = int(f[np.where(model < -3)[0][0] - 1])
        all_rows.append(dict(fs=fs, bits=bits, rate=fs * bits, decimation=AUDIO_RATE // fs,
                             fir_cutoff_hz=0.45 * fs, theoretical_tone_db=theory(bits),
                             tone_db=sqnr(x[guard:-guard], q[guard:-guard]),
                             speech_db=sqnr(voice_in[guard:-guard], voice_q[guard:-guard]),
                             predicted_pass_hz=model_cut, pass_hz=pass_hz, nyquist_hz=fs / 2,
                             f_hz=f.astype(int).tolist(), gain_db=levels.tolist()))
        ax.plot(f / 1000, levels, color=color, label=f"{fs / 1000:g} kS/s · {bits} bits")
    ax.axhline(-3, color="#64748b", ls="--", label="−3 dB criterion")
    ax.set(xlabel="Input tone (kHz)", ylabel="Gain relative to 100 Hz (dB)", ylim=(-24, 1))
    ax.legend(fontsize=8)
    save_fig(out, "team-rate-challenge", fig)
    return all_rows


def extensions(out):
    full_scale = tone(997, PCM_RATE, 0.999)
    _, four = quantizer(full_scale, 4)
    adaptive = floats(full_scale, blocks.float_to_short(1, 32767), vocoder.g721_encode_sb(),
                      vocoder.g721_decode_bs(), blocks.short_to_float(1, 32767))
    phase = (np.arange(12000) % 120) / 120
    square = np.where(phase < 0.5, 1, -1)
    product = {str(d): float(np.mean((phase < d) * square)) for d in (0.25, 0.5, 0.75)}
    triangle, _ = pwm_run(8000, 500, 0.8, 3000, triangle=True)
    saw, _ = pwm_run(8000, 500, 0.8, 3000)
    carriers = {}
    for label, sequence in (("saw", saw), ("triangle", triangle)):
        x_steady = sequence[PWM_RATE // 5:7 * PWM_RATE // 10]
        ref = line_amp(x_steady, 500, PWM_RATE)
        carriers[label] = {str(f): float(db_peak(line_amp(x_steady, f, PWM_RATE) / ref))
                           for f in (7500, 8000, 8500, 16000)}
    x = tone(1000, PCM_RATE, 0.8)
    delta = 2 ** (1 - 3)
    random = np.random.default_rng(SEED)
    _, clean = quantizer(x, 3)
    _, dithered = quantizer(x + random.uniform(-delta / 2, delta / 2, len(x)), 3)
    fig, ax = plt.subplots(figsize=(9.4, 3.2), layout="constrained")
    for samples, label, color in [(clean, "Without dither", BLUE), (dithered, "±Δ/2 uniform dither", ORANGE)]:
        err = db_peak(fft_amp(samples - x))
        ax.plot(np.arange(len(err)) / 1000, err, label=label, color=color, alpha=0.8, lw=0.8)
    ax.set(xlabel="Frequency (kHz)", ylabel="Quantization error (dBFS)", ylim=(-115, 0))
    ax.legend(fontsize=8)
    save_fig(out, "extension-dither", fig)
    for name, samples in (("clean", clean), ("dither", dithered)):
        audio(out, f"extension-{name}", np.tile(centered_fir(np.repeat(samples, 6), lowpass(AUDIO_RATE, 3600, 800)), 2))
    return dict(g721_db=sqnr(full_scale[1000:], adaptive[1000:]),
                uniform_4bit_db=sqnr(full_scale[1000:], four[1000:]), product_pwm_mean=product,
                carrier_comparison_dbc=carriers, dither=dict(clean_db=sqnr(x, clean), dithered_db=sqnr(x, dithered)))


def write_csv(out, name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice", type=Path, required=True)
    opt = parser.parse_args()
    for folder in ("audio", "plots"):
        (opt.out / folder).mkdir(parents=True, exist_ok=True)
    rate, voice = wavfile.read(opt.voice)
    if rate != AUDIO_RATE or voice.ndim != 1 or len(voice) < 2 * rate:
        raise ValueError("Provide at least 2 seconds of mono 48 kHz WAV")
    if voice.dtype.kind == "i":
        voice = voice.astype(float) / float(abs(int(np.iinfo(voice.dtype).min)))
    captures = {}
    record = {"metadata": dict(gnuradio=gr.version(), audio_rate_hz=AUDIO_RATE,
                              pcm_rate_hz=PCM_RATE, pwm_rate_hz=PWM_RATE, sps=SPS, seed=SEED,
                              voice_input=opt.voice.name, voice_rate_hz=rate, voice_input_samples=len(voice))}
    for name, action in (
        ("quantizer", lambda: dc_and_levels(opt.out, captures)),
        ("link", lambda: pcm_link(opt.out, captures)),
        ("codec", lambda: speech_and_compand(opt.out, voice, captures)),
        ("aliasing", lambda: aliasing(opt.out, voice, captures)),
        ("pwm", lambda: pwm(opt.out, captures)),
        ("challenge", lambda: challenge(opt.out, voice)),
        ("extensions", lambda: extensions(opt.out)),
    ):
        print(f"Running {name}", flush=True)
        record[name] = action()
    for name, rows in (
        ("quantizer_dc", record["quantizer"]["dc"]), ("link_noise", record["link"]["noise"]),
        ("eye_opening", record["link"]["eyes"]), ("pcm_sqnr", record["codec"]["sqnr"]),
        ("g711_sweep", record["codec"]["compand"]), ("pcm_aliasing", record["aliasing"]["rows"]),
        ("pwm_lines", record["pwm"]["lines"]), ("pwm_recovery", record["pwm"]["recovery"]),
        ("team_rate_challenge", record["challenge"]),
    ):
        write_csv(opt.out, name, rows)
    np.savez_compressed(opt.out / "traces.npz", **captures)
    (opt.out / "measurements.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
