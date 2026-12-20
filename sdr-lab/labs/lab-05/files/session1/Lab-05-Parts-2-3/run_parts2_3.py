"""Lab 05, Parts 2–3: GNU Radio BPSK/ASK phase sweeps with injected AWGN."""

import argparse
import csv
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
DELAY = 20
TX_SCALE = .5
TAU = 0
PHASE = 80
EBN0 = 17.5
WINDOW = 100_000
WINDOWS = 4
NOISE_SEED = 175
POWER_WINDOW = 100_000
SYMBOL_DELAY = (SPAN * SPS + DELAY) // SPS


def tx_chain(graph, mode, differential, symbol_count):
    bits = blocks.head(gr.sizeof_char, symbol_count)
    graph.connect(blocks.vector_source_b([0], True), digital.scrambler_bb(0x4001, 0x7F, 14), bits)
    mapping = digital.chunks_to_symbols_bc([-1, 1] if mode == 'BPSK' else [0, 1.414], 1)
    tx_rrc = filter.interp_fir_filter_ccf(SPS, rrc(SPS))
    channel = blocks.multiply_const_cc(np.exp(1j * np.deg2rad(PHASE)))
    chain = [bits]
    if differential:
        chain.append(digital.diff_encoder_bb(2, digital.DIFF_DIFFERENTIAL))
    graph.connect(*chain, mapping, tx_rrc, blocks.multiply_const_cc(TX_SCALE),
                  blocks.delay(gr.sizeof_gr_complex, DELAY), channel)
    return bits, channel


def rrc(gain):
    return filter.firdes.root_raised_cosine(gain, FS, FS / SPS, ALPHA, SPAN * SPS + 1)


def power_sink(graph, source):
    sink = blocks.vector_sink_f()
    graph.connect(source, blocks.complex_to_mag_squared(1), blocks.integrate_ff(POWER_WINDOW, 1), sink)
    return sink


def signal_power(mode, differential):
    graph = gr.top_block()
    _, channel = tx_chain(graph, mode, differential, 210_000)
    level = power_sink(graph, channel)
    graph.run()
    return steady_power(level)


def steady_power(sink):
    return float(np.mean(sink.data()[1:]) / POWER_WINDOW)


def run_cases(mode, differential, cases):
    sig_power = signal_power(mode, differential)
    amplitude = float(np.sqrt(sig_power * SPS / 10**(EBN0 / 10)))
    graph = gr.top_block()
    symbol_count = (WINDOWS + 1) * WINDOW + 20_000
    ref, channel = tx_chain(graph, mode, differential, symbol_count)
    ref_sink = blocks.vector_sink_b()
    graph.connect(ref, ref_sink)
    noise = analog.noise_source_c(analog.GR_GAUSSIAN, amplitude, NOISE_SEED)
    bounded_noise = blocks.head(gr.sizeof_gr_complex, symbol_count * SPS)
    summation = blocks.add_vcc(1)
    graph.connect(channel, (summation, 0))
    graph.connect(noise, bounded_noise, (summation, 1))
    noise_meter = power_sink(graph, bounded_noise)
    results = []
    for error_deg, detector, threshold in cases:
        phase = (PHASE + error_deg + 180) % 360 - 180
        rotation = blocks.multiply_const_cc(np.exp(-1j * np.deg2rad(phase)))
        receive_rrc = filter.fir_filter_ccf(1, rrc(1))
        sampler = blocks.keep_m_in_n(gr.sizeof_gr_complex, 1, SPS, TAU)
        agc = analog.agc_cc(1e-3, 1, 1, 65536)
        metric = blocks.complex_to_real(1) if detector == 'coherent' else blocks.complex_to_mag(1)
        decision = blocks.float_to_char(1, 1)
        graph.connect(summation, rotation, receive_rrc, sampler, agc, metric,
                      blocks.threshold_ff(threshold, threshold, 0), decision)
        if differential:
            diff_decoder = digital.diff_decoder_bb(2, digital.DIFF_DIFFERENTIAL)
            graph.connect(decision, diff_decoder)
            decision = diff_decoder
        decisions = blocks.vector_sink_b()
        checker = blocks.vector_sink_f()
        graph.connect(decision, decisions)
        graph.connect(decision, digital.descrambler_bb(0x4001, 0x7F, 14),
                      blocks.char_to_float(1, 1), blocks.integrate_ff(WINDOW, 1), checker)
        points = blocks.vector_sink_c()
        graph.connect(agc, points)
        results.append((error_deg, detector, threshold, phase, decisions, checker, points))
    graph.run()
    actual_ebn0 = float(10 * np.log10(sig_power*SPS / steady_power(noise_meter)))
    expected = np.asarray(ref_sink.data(), dtype=np.uint8)[WINDOW-SYMBOL_DELAY:(WINDOWS+1)*WINDOW-SYMBOL_DELAY]
    rows, views, logs = [], {}, []
    for error_deg, detector, threshold, phase, decisions, checker, points in results:
        counts = np.asarray(checker.data(), dtype=int)[1:WINDOWS+1]
        got = np.fromiter(decisions.data(), dtype=np.uint8)[WINDOW:(WINDOWS+1)*WINDOW]
        assert len(counts) == WINDOWS and len(got) == len(expected) == WINDOWS*WINDOW, (mode, differential, error_deg, len(counts), len(got), len(expected), len(checker.data()), len(decisions.data()), len(ref_sink.data()))
        direct_errors = np.count_nonzero((got != expected).reshape(WINDOWS, WINDOW), axis=1)
        row = dict(modulation=mode, differential=differential, phase_error_deg=error_deg,
                   receiver_phase_deg=phase, detector=detector, threshold=threshold, tau=TAU,
                   set_ebn0_db=EBN0, measured_ebn0_db=actual_ebn0, sig_dbfs=float(10*np.log10(sig_power)),
                   complex_noise_amplitude=amplitude, bits_checked=len(got), decided_ones=int(got.sum()), checker_ones=int(counts.sum()),
                   ber_reading=float(counts.sum()/len(got)), reference_bit_errors=int(direct_errors.sum()),
                   reference_ber=float(direct_errors.sum()/len(got)))
        rows.append(row)
        views[error_deg, detector] = np.asarray(points.data()[WINDOW:WINDOW+16_000])
        for block, (c, e) in enumerate(zip(counts, direct_errors), 1):
            logs.append(dict(modulation=mode, differential=differential, phase_error_deg=error_deg,
                             detector=detector, block_after_startup=block, bits=WINDOW,
                             checker_ones=int(c), reference_bit_errors=int(e)))
    return rows, views, logs, expected


def csv_save(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def figure_bpsk(output, rows, views):
    fig, grid = plt.subplots(2, 2, figsize=(9.4, 6.4), layout='constrained', height_ratios=(1.15, 1))
    for ax, error in zip(grid[0], (85, 95)):
        samples = views[error, 'coherent'][:4096]
        row = next(r for r in rows if r['phase_error_deg'] == error and not r['differential'])
        ax.scatter(samples.real, samples.imag, s=5, alpha=.25, color='#0f7bdc')
        ax.axvline(0, color='#ce6b21', linestyle='--')
        ax.set(title=f'BPSK phase error {error}° · checker {row["ber_reading"]:.3f}', xlabel='I', ylabel='Q',
               xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect='equal')
        ax.grid(alpha=.22)
    for ax, name, ylabel in zip(grid[1], ('ber_reading', 'reference_ber'), ('BER reading after descrambler', 'BER against transmitted bits')):
        for enabled, color in ((False, '#0f7bdc'), (True, '#ce6b21')):
            part = [r for r in rows if r['differential'] == enabled]
            ax.plot([row['phase_error_deg'] for row in part], [row[name] for row in part],
                    marker='o', label=f'Differential {"on" if enabled else "off"}', color=color)
        ax.set(xlabel='Phase error (°)', ylabel=ylabel, ylim=(-.03, 1.03))
        ax.grid(alpha=.22)
        ax.legend(loc='lower right', fontsize=8)
    fig.suptitle('BPSK phase ambiguity · injected AWGN · Eb/N₀ = 17.5 dB')
    fig.savefig(output / 'part2-bpsk-phase.png', dpi=165)
    plt.close(fig)


def figure_ask(output, rows, views):
    threshold = rows[0]['threshold']
    fig, grid = plt.subplots(2, 2, figsize=(9.4, 6.4), layout='constrained')
    for ax, error in zip(grid[0], (0, 90)):
        samples = views[error, 'coherent'][:4096]
        ax.scatter(samples.real, samples.imag, s=5, alpha=.25, color='#0f7bdc')
        ax.axvline(threshold, color='#ce6b21', linestyle='--')
        ax.set(title=f'ASK phase error {error}°', xlabel='I', ylabel='Q', xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), aspect='equal')
        ax.grid(alpha=.22)
    for ax, error in zip(grid[1], (0, 90)):
        for detector, color in (('coherent', '#0f7bdc'), ('envelope', '#ce6b21')):
            if (error, detector) not in views:
                continue
            samples = views[error, detector]
            samples = samples.real if detector == 'coherent' else abs(samples)
            row = next(r for r in rows if r['phase_error_deg'] == error and r['detector'] == detector)
            ax.hist(samples, bins=100, range=(-.6, 2.6), density=True, histtype='step', linewidth=1.3, color=color,
                    label=f'{detector} · checker {row["ber_reading"]:.3f}')
        ax.axvline(threshold, color='#536377', linestyle='--', linewidth=.9)
        ax.set(title=f'Decision metric at {error}°', xlabel='Detector output', ylabel='Density')
        ax.legend(fontsize=8)
    fig.suptitle('ASK coherent vs envelope detection · Eb/N₀ = 17.5 dB')
    fig.savefig(output / 'part3-ask-detectors.png', dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path.cwd())
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    b, bv, bl, _ = run_cases('BPSK', False, [(angle, 'coherent', 0) for angle in (0, 30, 60, 85, 95, 120, 180)])
    diff, _, dl, _ = run_cases('BPSK', True, [(angle, 'coherent', 0) for angle in (0, 95, 180)])
    a, av, al, expected = run_cases('ASK', False, [(angle, 'coherent', .90) for angle in (0, 45, 60, 90)] + [(90, 'envelope', .90)])
    ask_axis = av[0, 'coherent'].real
    labels = expected[:len(ask_axis)].astype(bool)
    off, on = float(np.median(ask_axis[~labels])), float(np.median(ask_axis[labels]))
    assert np.isclose(round(((off+on)/2) / .05) * .05, a[0]["threshold"]), (off, on)
    assert b[0]['reference_ber'] == diff[0]['reference_ber'] == a[0]['reference_ber'] == 0
    assert b[-1]['reference_ber'] == 1 and diff[-1]['reference_ber'] == 0
    assert a[-2]['decided_ones'] == a[-2]['checker_ones'] == 0 and a[-2]['reference_ber'] > .49
    assert all(abs(r['measured_ebn0_db']-EBN0) < .02 for r in b+diff+a)
    csv_save(out / 'part2-bpsk-phase.csv', b + diff)
    csv_save(out / 'part3-ask-detectors.csv', a)
    csv_save(out / 'ber-blocks.csv', bl + dl + al)
    figure_bpsk(out, b+diff, bv)
    figure_ask(out, a, av)
    settings = dict(gnu_radio=gr.version(), origin='Offline branch of lab05_bpsk_ask_sim.grc',
                    injected_noise_enabled=True, noise_seed=NOISE_SEED, ebn0_db=EBN0,
                    sample_rate_hz=FS, sps=SPS, alpha=ALPHA, rrc_span_symbols=SPAN,
                    channel_delay_samples=DELAY, tx_amplitude=TX_SCALE, reference_phase_deg=PHASE,
                    tau=TAU, reference_symbol_delay=SYMBOL_DELAY, block_bits=WINDOW, blocks_per_case=WINDOWS,
                    startup_bits_excluded=WINDOW, ask_threshold=a[0]['threshold'], ask_aligned_median_off=off,
                    ask_aligned_median_on=on, part2=b+diff, part3=a)
    (out / 'measurements.json').write_text(json.dumps(settings, indent=2)+'\n', encoding='utf-8')
    for r in b+diff+a:
        print(r['modulation'], r['differential'], r['detector'], r['phase_error_deg'],
              f'checker={r["ber_reading"]:.6g}', f'bit comparison={r["reference_ber"]:.6g}',
              f'sig_db={r["sig_dbfs"]:.3f}', f'measured Eb/N0={r["measured_ebn0_db"]:.4f}')
    print(f'ASK cluster medians {off:.4f}, {on:.4f}')


if __name__ == '__main__':
    main()
