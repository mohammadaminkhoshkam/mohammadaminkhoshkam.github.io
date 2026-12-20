"""Lab 05, Part 1: finite, headless run of the BPSK branch of lab05_bpsk_ask_sim.grc.
Run in a GNU Radio Python environment: python run_bpsk_part1.py --out .
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from gnuradio import analog, blocks, digital, filter, gr

FS = 1_000_000
SPS = 10
ALPHA = 0.35
SPAN = 11
TX_SCALE = 0.5
CHANNEL_PHASE = 80
CHANNEL_DELAY = 20
BITS_PER_READING = 100_000
MASK, SEED, REGISTER = 0x4001, 0x7F, 14
IQ_COUNT = 2 * FS
IQ_SKIP = FS


def rrc(gain):
    return filter.firdes.root_raised_cosine(gain, FS, FS / SPS, ALPHA, SPAN * SPS + 1)


def channel_capture():
    graph = gr.top_block()
    zero_bits = blocks.vector_source_b([0], True)
    send_bits = digital.scrambler_bb(MASK, SEED, REGISTER)
    symbols = digital.chunks_to_symbols_bc([-1, 1], 1)
    tx_rrc = filter.interp_fir_filter_ccf(SPS, rrc(SPS))
    scale = blocks.multiply_const_cc(TX_SCALE)
    delay = blocks.delay(gr.sizeof_gr_complex, CHANNEL_DELAY)
    rotate = blocks.multiply_const_cc(np.exp(1j * np.deg2rad(CHANNEL_PHASE)))
    iq = blocks.vector_sink_c()
    level = blocks.vector_sink_f()
    duration = blocks.head(gr.sizeof_gr_complex, IQ_SKIP + IQ_COUNT)
    graph.connect(zero_bits, send_bits, symbols, tx_rrc, scale, delay, rotate, duration, iq)
    graph.connect(duration, blocks.rms_cf(1e-4), blocks.nlog10_ff(20, 1, 0), level)
    graph.run()
    stream = np.asarray(iq.data(), dtype=np.complex64)
    meter = np.asarray(level.data())
    assert len(stream) == IQ_SKIP + IQ_COUNT
    return stream, float(np.median(meter[IQ_SKIP:]))


def inspect_receiver(iq, phases, offsets):
    graph = gr.top_block()
    source = blocks.vector_source_c(iq, False)
    outputs = {}
    for phase in phases:
        rotate = blocks.multiply_const_cc(np.exp(-1j * np.deg2rad(phase)))
        rx_rrc = filter.fir_filter_ccf(1, rrc(1))
        graph.connect(source, rotate, rx_rrc)
        for tau in offsets:
            selector = blocks.keep_m_in_n(gr.sizeof_gr_complex, 1, SPS, tau)
            agc = analog.agc_cc(1e-3, 1.0, 1.0, 65536)
            points = blocks.vector_sink_c()
            err_count = blocks.vector_sink_f()
            graph.connect(rx_rrc, selector, agc, points)
            graph.connect(agc, blocks.complex_to_real(1), blocks.threshold_ff(0, 0, 0),
                          blocks.float_to_char(1, 1), digital.descrambler_bb(MASK, SEED, REGISTER),
                          blocks.char_to_float(1, 1), blocks.integrate_ff(BITS_PER_READING, 1), err_count)
            outputs[(phase, tau)] = (points, err_count)
    graph.run()
    return {key: (np.asarray(points.data())[10_000:], np.asarray(error_count.data()).astype(int)[1:])
            for key, (points, error_count) in outputs.items()}


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def readings(points, counts, phase, tau):
    # Distance to the nearest ideal BPSK point after AGC. Lower is better.
    error = points - np.where(points.real >= 0, 1, -1)
    bits = len(counts) * BITS_PER_READING
    return dict(tau_samples=tau, receiver_phase_deg=phase, rms_constellation_error_pct=100 * float(np.sqrt(np.mean(abs(error)**2))),
                abs_i_p05=float(np.percentile(abs(points.real), 5)), abs_i_median=float(np.median(abs(points.real))),
                bits_after_startup=bits, checker_ones=int(counts.sum()), ber_reading=float(counts.sum() / bits))


def plots(output, sweep, results, phases, best, worst):
    phase, alternate = phases
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.4), layout='constrained')
    for ax, (p, t, label) in zip(axs.ravel(), (
        (phase, best, 'Best timing and reference phase'), (phase, worst, 'Worst timing'),
        (alternate, best, 'Same axis, opposite bit decisions'),
    )):
        points, counts = results[p, t]
        ax.scatter(points[:4096].real, points[:4096].imag, s=12, alpha=.30, color='#0f7bdc')
        ax.scatter([-1, 1], [0, 0], s=70, marker='+', color='#ce6b21')
        ax.set(title=f'{label}\nτ={t}, phase={p}°, checker={counts.mean()/BITS_PER_READING:.5g}',
               xlim=(-2, 2), ylim=(-1.5, 1.5), xlabel='I', ylabel='Q')
        ax.set_aspect('equal')
        ax.grid(alpha=.22)
    ax = axs[1, 1]
    for t, color, label in ((best, '#0f7bdc', 'Best timing'), (worst, '#ce6b21', 'Worst timing')):
        samples = results[phase, t][0].real
        ax.hist(samples, bins=100, range=(-2.5, 2.5), density=True, histtype='step', linewidth=1.3, label=f'{label} τ={t}', color=color)
    ax.axvline(0, color='#536377', linestyle='--', linewidth=.9)
    ax.set(title='Decision-variable histogram', xlabel='I after AGC', ylabel='Density')
    ax.legend()
    fig.suptitle('BPSK receiver alignment · no injected noise')
    fig.savefig(output / 'constellations-and-histogram.png', dpi=165)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout='constrained')
    ax.plot([row['tau_samples'] for row in sweep], [row['rms_constellation_error_pct'] for row in sweep],
            marker='o', color='#0f7bdc')
    ax.set(title='BPSK sampling-phase sweep', xlabel='Sampling offset τ (samples)', ylabel='RMS distance to nearest ideal point (%)', xticks=range(SPS))
    ax.grid(alpha=.26)
    fig.savefig(output / 'timing-sweep.png', dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path.cwd())
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    iq, meter_dbfs = channel_capture()
    stable = iq[IQ_SKIP:]
    dbfs = 10 * np.log10(np.mean(abs(stable)**2))
    axis = np.rad2deg(np.angle(np.mean(stable**2))) / 2
    candidate = round(float(axis))
    opposite = (candidate + 180 + 180) % 360 - 180
    alignments = inspect_receiver(iq, (candidate, opposite), range(SPS))
    phase, alternate = sorted((candidate, opposite), key=lambda p: sum(alignments[p, 0][1]))
    sweep = [readings(*alignments[phase, tau], phase, tau) for tau in range(SPS)]
    best = min(sweep, key=lambda row: row['rms_constellation_error_pct'])['tau_samples']
    worst = max(sweep, key=lambda row: row['rms_constellation_error_pct'])['tau_samples']
    phase_test = [readings(*alignments[p, best], p, best) for p in (phase, alternate)]
    assert phase_test[0]['ber_reading'] == 0 and phase_test[1]['ber_reading'] == 1
    assert len(stable) == IQ_COUNT
    iq_file = out / 'lab05_bpsk_part1_2s.cf32'
    iq_file.write_bytes(stable.astype('<c8', copy=False).tobytes())
    write_table(out / 'timing-sweep.csv', sweep)
    write_table(out / 'phase-check.csv', phase_test)
    write_table(out / 'ber-blocks.csv', [dict(receiver_phase_deg=p, tau_samples=best, block_after_startup=i,
                                               checked_bits=BITS_PER_READING, checker_ones=int(count),
                                               ber_reading=count / BITS_PER_READING)
                                       for p in (phase, alternate) for i, count in enumerate(alignments[p, best][1], 1)])
    plots(out, sweep, alignments, (phase, alternate), best, worst)
    with iq_file.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    info = dict(gnu_radio=gr.version(), origin='Offline BPSK branch of lab05_bpsk_ask_sim.grc', sample_rate_hz=FS, samples_per_symbol=SPS,
                symbol_rate_hz=FS // SPS, rolloff=ALPHA, rrc_span_symbols=SPAN, rrc_taps=SPAN*SPS+1, digital_tx_amplitude=TX_SCALE,
                channel_delay_samples=CHANNEL_DELAY, channel_phase_deg=CHANNEL_PHASE, threshold=0, differential_enabled=False,
                injected_noise_enabled=False, hardware_rx_gain_db=None, level_dbfs=float(dbfs), gui_meter_equivalent_dbfs=meter_dbfs,
                suggested_sig_db=round(float(dbfs),2), estimated_constellation_axis_deg=float(axis), best_tau=best, worst_tau=worst,
                decision_startup_skip_symbols=10_000, discarded_checker_blocks=1, phase_test=phase_test,
                iq=dict(filename=iq_file.name, samples=IQ_COUNT, bytes=iq_file.stat().st_size, duration_s=IQ_COUNT/FS,
                        skip_samples=IQ_SKIP, format='little-endian complex float32 (I, Q)', sha256=digest))
    (out / 'measurements.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
