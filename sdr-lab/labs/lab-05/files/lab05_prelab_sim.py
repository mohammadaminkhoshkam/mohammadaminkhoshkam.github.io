"""Rebuild the Lab 5 pre-lab figures and JSON with GNU Radio 3.10, NumPy and SciPy.

Run: python lab05_prelab_sim.py --out path/to/sdr-lab/lab-05
The flowgraphs run on vector sources and sinks; no SDR or display is required.
"""

import argparse
import json
from math import ceil, log10
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import analog, blocks, digital, filter, gr
from scipy import optimize, signal, special, stats

FS = 32_000
SPS = 4
RS = FS // SPS
ALPHA = 0.35
RX_TAPS = 49
RX_OFFSET = 2
SEED = 51435
BLUE, ORANGE, GREEN = '#0f7bdc', '#ce6b21', '#16816e'


def run_chain(source, *chain, sink):
    graph = gr.top_block()
    graph.connect(source, *chain, sink)
    graph.run()
    return np.asarray(sink.data())


def tx_modulator(constellation, alpha):
    return digital.generic_mod(
        constellation, differential=False, samples_per_symbol=SPS,
        excess_bw=alpha, truncate=True,
    )


def capture_modulator(payload, constellation, alpha=ALPHA, match=False):
    graph = gr.top_block()
    mod = tx_modulator(constellation, alpha)
    tx = blocks.vector_sink_c()
    graph.connect(blocks.vector_source_b(payload.tolist()), mod, tx)
    if match:
        taps = filter.firdes.root_raised_cosine(1, FS, RS, alpha, RX_TAPS)
        rrc = filter.fir_filter_ccf(1, taps)
        matched = blocks.vector_sink_c()
        selected = blocks.vector_sink_c()
        graph.connect(mod, rrc, matched)
        graph.connect(rrc, blocks.keep_m_in_n(gr.sizeof_gr_complex, 1, SPS, RX_OFFSET), selected)
    graph.run()
    raw = np.asarray(tx.data())
    if match:
        return raw, np.asarray(matched.data()), np.asarray(selected.data())
    return raw


def best_alignment(capture, symbols, start=80, length=2000):
    reference = symbols[start:start + length]
    energy = np.vdot(reference, reference).real
    candidates = []
    for delay in range(SPS * 12):
        samples = capture[start * SPS + delay:(start + length) * SPS + delay:SPS]
        gain = np.vdot(reference, samples) / energy
        evm = np.linalg.norm(samples - gain * reference) / (abs(gain) * np.sqrt(energy))
        candidates.append((evm, delay, gain, samples))
    return min(candidates, key=lambda result: result[0])


def save(figure, output, filename):
    figure.savefig(output / filename, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(figure)


def constellations(output, payload):
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 5.7), layout='constrained')
    results = {}
    for row, (name, direct_points, constructor) in enumerate((
        ('BPSK', [-1, 1], digital.constellation_bpsk),
        ('QPSK', [1, 1j, -1, -1j], digital.constellation_qpsk),
    )):
        constellation = constructor().base()
        bits_per_symbol = constellation.bits_per_symbol()
        chunks = np.unpackbits(payload).reshape(-1, bits_per_symbol)
        indices = chunks @ (2 ** np.arange(bits_per_symbol - 1, -1, -1))
        direct = run_chain(
            blocks.vector_source_b(indices[:2000].tolist()),
            digital.chunks_to_symbols_bc(direct_points), sink=blocks.vector_sink_c(),
        )
        raw, matched, selected = capture_modulator(payload, constellation, match=True)
        native_points = np.asarray(constellation.points())
        if constellation.apply_pre_diff_code():
            indices = np.asarray(constellation.pre_diff_code())[indices]
        ideal = native_points[indices]
        raw_evm, tx_delay, _, _ = best_alignment(raw, ideal)
        evm, rx_delay, gain, decisions = best_alignment(matched, ideal)
        assert rx_delay % SPS == RX_OFFSET
        first_decision = 80 + rx_delay // SPS
        np.testing.assert_array_equal(decisions, selected[first_decision:first_decision + len(decisions)])
        estimated = np.argmin(abs(decisions[:, None] / gain - native_points[None, :]), axis=1)
        errors = int(np.count_nonzero(estimated != indices[80:80 + len(decisions)]))
        results[name] = dict(
            tx_delay_samples=tx_delay, rx_delay_samples=rx_delay, rx_offset=RX_OFFSET,
            tx_center_evm_percent=float(100 * raw_evm), rx_evm_percent=float(100 * evm),
            reference_symbols=len(decisions), symbol_errors=errors,
            native_points=[[float(z.real), float(z.imag)] for z in native_points],
        )
        for ax, title, samples in zip(axes[row], (
            'Chunks to Symbols', 'Modulator output', 'RX RRC + symbol sampler',
        ), (direct, raw[320:8320], decisions)):
            ax.scatter(samples.real, samples.imag, s=6, alpha=.26, color=BLUE, linewidths=0)
            if title != 'Modulator output':
                references = direct_points if title == 'Chunks to Symbols' else native_points
                ref = np.asarray(references)
                ax.scatter(ref.real, ref.imag, marker='+', s=62, linewidths=1.2, color=ORANGE)
            ax.set(title=f'{name} · {title}', xlabel='I', ylabel='Q', xlim=(-2.2, 2.2), ylim=(-2.2, 2.2))
            ax.set_aspect('equal')
            ax.grid(alpha=.22)
    save(figure, output, 'constellations.png')
    return results


def rolloff_spectra(output, payload):
    figure, ax = plt.subplots(figsize=(8, 3.15), layout='constrained')
    constellation = digital.constellation_qpsk().base()
    settings = []
    for alpha, color in zip((.01, .35, 1.), (BLUE, GREEN, ORANGE)):
        raw = capture_modulator(payload, constellation, alpha)[256:-256]
        f, psd = signal.welch(raw, FS, nperseg=1024, return_onesided=False)
        order = np.argsort(abs(f))
        radius = abs(f[order[np.searchsorted(np.cumsum(psd[order]), .99 * psd.sum())]])
        edge = (1 + alpha) * RS / 2
        settings.append(dict(alpha=alpha, ideal_width_hz=2 * edge, measured_99_width_hz=2 * radius))
        ax.plot(np.fft.fftshift(f) / 1000, 10 * np.log10(np.fft.fftshift(psd) / max(psd)),
                color=color, label=f'α = {alpha:g}, edge ±{edge/1000:g} kHz', linewidth=1.35)
    ax.set(xlabel='Baseband frequency (kHz)', ylabel='Relative PSD (dB)', xlim=(-12, 12), ylim=(-65, 3))
    ax.grid(alpha=.25)
    ax.legend(loc='lower center', ncol=1, fontsize=8)
    save(figure, output, 'rolloff.png')
    return settings


def envelope_ber(gamma):
    # z = r / sqrt(N0/2). At the ML threshold, log(I0(sqrt(4γ)*z)) = 2γ.
    a = 2 * np.sqrt(gamma)
    log_i0 = lambda x: np.log(special.i0e(x)) + x
    threshold = optimize.brentq(lambda z: log_i0(a * z) - 2 * gamma, 0, a + 8)
    miss = stats.ncx2.cdf(threshold**2, df=2, nc=a**2)
    false_alarm = np.exp(-threshold**2 / 2)
    return float((miss + false_alarm) / 2), float(threshold)


def error_curves(output, rng):
    db = np.linspace(0, 14, 141)
    gamma = 10 ** (db / 10)
    coherent_bpsk = special.ndtr(-np.sqrt(2 * gamma))
    coherent_ask = special.ndtr(-np.sqrt(gamma))
    envelope_ask = [envelope_ber(g)[0] for g in gamma]
    figure, ax = plt.subplots(figsize=(8.5, 3.8), layout='constrained')
    for curve, color, label in zip((coherent_bpsk, coherent_ask, envelope_ask), (BLUE, GREEN, ORANGE), (
        'Coherent BPSK', 'Coherent ASK / OOK', 'Envelope ASK / OOK (optimal threshold)',
    )):
        ax.semilogy(db, curve, color=color, label=label, linewidth=1.7)

    points = []
    trials, batch = 8_000_000, 250_000
    for level in (4, 6, 8, 10):
        g = 10 ** (level / 10)
        bpsk_theory = special.ndtr(-np.sqrt(2 * g))
        ask_theory = special.ndtr(-np.sqrt(g))
        envelope_theory, threshold = envelope_ber(g)
        counts = np.zeros(3, dtype=int)
        for _ in range(trials // batch):
            bits = rng.integers(0, 2, size=batch, dtype=np.int8).astype(bool)
            noise_i, noise_q = rng.standard_normal((2, batch))
            bpsk_i = np.where(bits, np.sqrt(2 * g), -np.sqrt(2 * g)) + noise_i
            ask_i = bits * (2 * np.sqrt(g)) + noise_i
            counts += [np.count_nonzero((bpsk_i >= 0) != bits),
                       np.count_nonzero((ask_i >= np.sqrt(g)) != bits),
                       np.count_nonzero((np.hypot(ask_i, noise_q) >= threshold) != bits)]
        theory = np.array([bpsk_theory, ask_theory, envelope_theory])
        for errors, p, color in zip(counts, theory, (BLUE, GREEN, ORANGE)):
            if errors:
                ax.semilogy(level, errors / trials, marker='o', linestyle='none', color=color,
                            markerfacecolor='white', markersize=4)
            assert abs(errors - trials * p) < 6 * np.sqrt(trials * p * (1 - p))
        expected_bits = ceil(100 / bpsk_theory)
        points.append(dict(ebn0_db=level, noise_amp=np.sqrt(.01 * SPS / g),
                           bpsk_100_bits=expected_bits, bpsk_100_seconds=expected_bits / 100_000,
                           theory=theory.tolist(), simulated_counts=counts.tolist(), trials=trials))
    ax.set(xlim=(0, 14), ylim=(5e-13, .5), xticks=np.arange(0, 15, 2),
           xlabel='$E_b/N_0$ (dB)', ylabel='Bit error probability / rate')
    ax.grid(which='major', alpha=.3)
    ax.legend(loc='lower left', fontsize=9)
    save(figure, output, 'ber.png')
    return points


def check_blocks():
    impulse = [0] * 30 + [1] + [0] * 31
    checks = {}
    for mask in (0x4001, 0x0003):
        descrambled = run_chain(blocks.vector_source_b(impulse),
                                digital.descrambler_bb(mask, 0, 14), sink=blocks.vector_sink_b())
        checks[f'{mask:#06x}'] = (np.flatnonzero(descrambled) - 30).tolist()
    assert checks == {'0x4001': [0, 1, 15], '0x0003': [0, 14, 15]}
    noise = run_chain(analog.noise_source_c(analog.GR_GAUSSIAN, .1, 17),
                      blocks.head(gr.sizeof_gr_complex, 200_000), sink=blocks.vector_sink_c())
    return dict(descrambler_error_offsets=checks, noise_power_at_amp_0_1=float(np.mean(abs(noise)**2)),
                noise_i_variance=float(noise.real.var()), noise_q_variance=float(noise.imag.var()),
                alpha_zero_finite_taps=bool(np.all(np.isfinite(
                    filter.firdes.root_raised_cosine(32, 32, 1, 0, 32 * 11 * SPS)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path.cwd())
    args = parser.parse_args()
    image_dir = args.out / 'img'
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    payload = rng.integers(0, 256, size=8192, dtype=np.uint8)
    p_false_alarm = special.ndtr(-np.sqrt(10))
    p_miss = special.ndtr((1 - 2 * 10**(-3/20)) * np.sqrt(10))
    tx_dbm = 7 - 70 + 20 * log10(.5)
    thermal_dbm = -174 + 10 * log10(135_000) + 6
    data = dict(gnu_radio=gr.version(), seed=SEED, sample_rate_hz=FS, samples_per_symbol=SPS,
                rolloff=ALPHA, constellation=constellations(image_dir, payload),
                rolloff_sweep=rolloff_spectra(image_dir, payload),
                ber_and_design=error_curves(image_dir, rng),
                ask_threshold_drop=dict(false_alarm=p_false_alarm, miss=p_miss, ber=(p_false_alarm + p_miss)/2),
                link_budget=dict(rx_signal_dbm=tx_dbm, noise_dbm=thermal_dbm, snr_db=tx_dbm - thermal_dbm),
                block_checks=check_blocks())
    (args.out / 'prelab-data.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(f'Rebuilt 3 figures and prelab-data.json with GNU Radio {gr.version()}')


if __name__ == '__main__':
    main()
