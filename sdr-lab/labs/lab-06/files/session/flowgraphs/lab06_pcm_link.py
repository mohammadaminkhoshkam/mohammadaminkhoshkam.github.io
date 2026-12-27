#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: SDR Lab 04 - PCM coder, line signal and decoder
# Author: SDR Lab
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from PyQt5 import QtCore
from gnuradio import analog
from gnuradio import audio
from gnuradio import blocks
from gnuradio import digital
from gnuradio import filter
from gnuradio.filter import firdes
from gnuradio import gr
from gnuradio.fft import window
import sys
import signal
from PyQt5 import Qt
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
import sip
import threading



class lab04_pcm_link(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "SDR Lab 04 - PCM coder, line signal and decoder", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("SDR Lab 04 - PCM coder, line signal and decoder")
        qtgui.util.check_set_qss()
        try:
            self.setWindowIcon(Qt.QIcon.fromTheme('gnuradio-grc'))
        except BaseException as exc:
            print(f"Qt GUI: Could not set Icon: {str(exc)}", file=sys.stderr)
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_pcm_link")

        try:
            geometry = self.settings.value("geometry")
            if geometry:
                self.restoreGeometry(geometry)
        except BaseException as exc:
            print(f"Qt GUI: Could not restore geometry: {str(exc)}", file=sys.stderr)
        self.flowgraph_started = threading.Event()

        ##################################################
        # Variables
        ##################################################
        self.n_bits = n_bits = 4
        self.fs = fs = 8000
        self.sps = sps = 8
        self.bit_rate = bit_rate = fs*n_bits
        self.volume = volume = 0.05
        self.noise_amp = noise_amp = 0
        self.line_rate = line_rate = bit_rate*sps
        self.f_m = f_m = 997
        self.chan_bw = chan_bw = 100e3
        self.a_m = a_m = 0.9

        ##################################################
        # Blocks
        ##################################################

        self._f_m_range = qtgui.Range(50, 3400, 1, 997, 200)
        self._f_m_win = qtgui.RangeWidget(self._f_m_range, self.set_f_m, "Tone frequency (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._f_m_win)
        self._chan_bw_range = qtgui.Range(10e3, 250e3, 1e3, 100e3, 200)
        self._chan_bw_win = qtgui.RangeWidget(self._chan_bw_range, self.set_chan_bw, "Channel bandwidth for the eye (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._chan_bw_win)
        self._a_m_range = qtgui.Range(0, 1, 0.01, 0.9, 200)
        self._a_m_win = qtgui.RangeWidget(self._a_m_range, self.set_a_m, "Tone amplitude", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._a_m_win)
        self._volume_range = qtgui.Range(0, 1, 0.01, 0.05, 200)
        self._volume_win = qtgui.RangeWidget(self._volume_range, self.set_volume, "Volume", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._volume_win)
        self.vol = blocks.multiply_const_ff(volume)
        self.tone = analog.sig_source_f(fs, analog.GR_SIN_WAVE, f_m, a_m, 0, 0)
        self.to_byte = blocks.float_to_char(1, 1)
        self.sqnr_sub = blocks.sub_ff(1)
        self.sqnr_rms_s = blocks.rms_ff((1e-3))
        self.sqnr_rms_e = blocks.rms_ff((1e-3))
        self.sqnr_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.sqnr_num.set_update_time(0.10)
        self.sqnr_num.set_title("Output SQNR (dB)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['dB', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.sqnr_num.set_min(i, 0)
            self.sqnr_num.set_max(i, 110)
            self.sqnr_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.sqnr_num.set_label(i, "Data {0}".format(i))
            else:
                self.sqnr_num.set_label(i, labels[i])
            self.sqnr_num.set_unit(i, units[i])
            self.sqnr_num.set_factor(i, factor[i])

        self.sqnr_num.enable_autoscale(False)
        self._sqnr_num_win = sip.wrapinstance(self.sqnr_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._sqnr_num_win)
        self.sqnr_log_s = blocks.nlog10_ff(20, 1, 0)
        self.sqnr_log_e = blocks.nlog10_ff(20, 1, 0)
        self.slicer = digital.binary_slicer_fb()
        self.serialise = blocks.unpack_k_bits_bb(n_bits)
        self.reconstruct = filter.fir_filter_fff(
            1,
            firdes.low_pass(
                1,
                48000,
                (0.45*fs),
                (0.1*fs),
                window.WIN_HAMMING,
                6.76))
        self.q_unscale = blocks.multiply_const_ff((2.0**(1 - n_bits)))
        self.q_scale = blocks.multiply_const_ff((2**(n_bits - 1)))
        self.q_round = blocks.float_to_short(1, 1)
        self.q_code = blocks.short_to_float(1, 1)
        self.out_error = blocks.sub_ff(1)
        self.offset_remove = blocks.add_const_bb((256 - 2**(n_bits - 1)))
        self.offset_binary = blocks.add_const_bb((2**(n_bits - 1)))
        self.nrz_shift = blocks.add_const_ff((-0.5))
        self.nrz_scale = blocks.multiply_const_ff(2)
        self._noise_amp_range = qtgui.Range(0, 1.5, 0.01, 0, 200)
        self._noise_amp_win = qtgui.RangeWidget(self._noise_amp_range, self.set_noise_amp, "Channel noise (rms)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._noise_amp_win)
        self.noise = analog.noise_source_f(analog.GR_GAUSSIAN, noise_amp, 0)
        self.line_spec = qtgui.freq_sink_f(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            line_rate, #bw
            "Line-signal spectrum", #name
            1,
            None # parent
        )
        self.line_spec.set_update_time(0.10)
        self.line_spec.set_y_axis((-120), 0)
        self.line_spec.set_y_label('Relative Gain', 'dB')
        self.line_spec.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.line_spec.enable_autoscale(False)
        self.line_spec.enable_grid(True)
        self.line_spec.set_fft_average(0.1)
        self.line_spec.enable_axis_labels(True)
        self.line_spec.enable_control_panel(True)
        self.line_spec.set_fft_window_normalized(False)


        self.line_spec.set_plot_pos_half(not True)

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.line_spec.set_line_label(i, "Data {0}".format(i))
            else:
                self.line_spec.set_line_label(i, labels[i])
            self.line_spec.set_line_width(i, widths[i])
            self.line_spec.set_line_color(i, colors[i])
            self.line_spec.set_line_alpha(i, alphas[i])

        self._line_spec_win = sip.wrapinstance(self.line_spec.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._line_spec_win)
        self.line_scope = qtgui.time_sink_f(
            (sps*n_bits*4), #size
            line_rate, #samp_rate
            "PCM line signal (NRZ) with noise", #name
            1, #number of inputs
            None # parent
        )
        self.line_scope.set_update_time(0.10)
        self.line_scope.set_y_axis(-2.5, 2.5)

        self.line_scope.set_y_label('Amplitude', "")

        self.line_scope.enable_tags(True)
        self.line_scope.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.line_scope.enable_autoscale(False)
        self.line_scope.enable_grid(True)
        self.line_scope.enable_axis_labels(True)
        self.line_scope.enable_control_panel(False)
        self.line_scope.enable_stem_plot(False)


        labels = ['', '', '', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(1):
            if len(labels[i]) == 0:
                self.line_scope.set_line_label(i, "Data {0}".format(i))
            else:
                self.line_scope.set_line_label(i, labels[i])
            self.line_scope.set_line_width(i, widths[i])
            self.line_scope.set_line_color(i, colors[i])
            self.line_scope.set_line_style(i, styles[i])
            self.line_scope.set_line_marker(i, markers[i])
            self.line_scope.set_line_alpha(i, alphas[i])

        self._line_scope_win = sip.wrapinstance(self.line_scope.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._line_scope_win)
        self.line_hold = blocks.repeat(gr.sizeof_float*1, sps)
        self.hold = blocks.repeat(gr.sizeof_float*1, (int(48000/fs)))
        self.eye_channel = filter.fir_filter_fff(
            1,
            firdes.low_pass(
                1,
                line_rate,
                chan_bw,
                (chan_bw/4),
                window.WIN_HAMMING,
                6.76))
        self.eye = qtgui.eye_sink_f(
            (sps*64), #size
            line_rate, #samp_rate
            1, #number of inputs
            None
        )
        self.eye.set_update_time(0.10)
        self.eye.set_samp_per_symbol(sps)
        self.eye.set_y_axis(-2, 2)

        self.eye.set_y_label('Amplitude', "")

        self.eye.enable_tags(True)
        self.eye.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.eye.enable_autoscale(False)
        self.eye.enable_grid(True)
        self.eye.enable_axis_labels(True)
        self.eye.enable_control_panel(False)


        labels = ['Signal 1', 'Signal 2', 'Signal 3', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'blue', 'blue', 'blue', 'blue',
            'blue', 'blue', 'blue', 'blue', 'blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(1):
            if len(labels[i]) == 0:
                self.eye.set_line_label(i, "Eye[Data {0}]".format(i))
            else:
                self.eye.set_line_label(i, labels[i])
            self.eye.set_line_width(i, widths[i])
            self.eye.set_line_color(i, colors[i])
            self.eye.set_line_style(i, styles[i])
            self.eye.set_line_marker(i, markers[i])
            self.eye.set_line_alpha(i, alphas[i])

        self._eye_win = sip.wrapinstance(self.eye.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._eye_win)
        self.errors_float = blocks.char_to_float(1, 1)
        self.deserialise = blocks.pack_k_bits_bb(n_bits)
        self.dec_unscale = blocks.multiply_const_ff((2.0**(1 - n_bits)))
        self.dec_scope = qtgui.time_sink_f(
            64, #size
            fs, #samp_rate
            "Quantised (blue) and decoded (red) samples", #name
            2, #number of inputs
            None # parent
        )
        self.dec_scope.set_update_time(0.10)
        self.dec_scope.set_y_axis(-1.2, 1.2)

        self.dec_scope.set_y_label('Amplitude', "")

        self.dec_scope.enable_tags(True)
        self.dec_scope.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.dec_scope.enable_autoscale(False)
        self.dec_scope.enable_grid(True)
        self.dec_scope.enable_axis_labels(True)
        self.dec_scope.enable_control_panel(False)
        self.dec_scope.enable_stem_plot(False)


        labels = ['quantised', 'decoded', '', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(2):
            if len(labels[i]) == 0:
                self.dec_scope.set_line_label(i, "Data {0}".format(i))
            else:
                self.dec_scope.set_line_label(i, labels[i])
            self.dec_scope.set_line_width(i, widths[i])
            self.dec_scope.set_line_color(i, colors[i])
            self.dec_scope.set_line_style(i, styles[i])
            self.dec_scope.set_line_marker(i, markers[i])
            self.dec_scope.set_line_alpha(i, alphas[i])

        self._dec_scope_win = sip.wrapinstance(self.dec_scope.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._dec_scope_win)
        self.code_float = blocks.char_to_float(1, 1)
        self.channel = blocks.add_vff(1)
        self.bits_float = blocks.char_to_float(1, 1)
        self.bit_sampler = blocks.keep_m_in_n(gr.sizeof_float, 1, sps, (sps//2))
        self.bit_compare = blocks.xor_bb()
        self.ber_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.ber_num.set_update_time(0.10)
        self.ber_num.set_title("Bit error rate")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.ber_num.set_min(i, 0)
            self.ber_num.set_max(i, 0.5)
            self.ber_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.ber_num.set_label(i, "Data {0}".format(i))
            else:
                self.ber_num.set_label(i, labels[i])
            self.ber_num.set_unit(i, units[i])
            self.ber_num.set_factor(i, factor[i])

        self.ber_num.enable_autoscale(False)
        self._ber_num_win = sip.wrapinstance(self.ber_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._ber_num_win)
        self.ber_avg = filter.single_pole_iir_filter_ff((2e-5), 1)
        self.audio_out = audio.sink(48000, '', True)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.ber_avg, 0), (self.ber_num, 0))
        self.connect((self.bit_compare, 0), (self.errors_float, 0))
        self.connect((self.bit_sampler, 0), (self.slicer, 0))
        self.connect((self.bits_float, 0), (self.nrz_shift, 0))
        self.connect((self.channel, 0), (self.bit_sampler, 0))
        self.connect((self.channel, 0), (self.eye_channel, 0))
        self.connect((self.channel, 0), (self.line_scope, 0))
        self.connect((self.code_float, 0), (self.dec_unscale, 0))
        self.connect((self.dec_unscale, 0), (self.dec_scope, 1))
        self.connect((self.dec_unscale, 0), (self.hold, 0))
        self.connect((self.dec_unscale, 0), (self.out_error, 0))
        self.connect((self.deserialise, 0), (self.offset_remove, 0))
        self.connect((self.errors_float, 0), (self.ber_avg, 0))
        self.connect((self.eye_channel, 0), (self.eye, 0))
        self.connect((self.hold, 0), (self.reconstruct, 0))
        self.connect((self.line_hold, 0), (self.channel, 0))
        self.connect((self.line_hold, 0), (self.line_spec, 0))
        self.connect((self.noise, 0), (self.channel, 1))
        self.connect((self.nrz_scale, 0), (self.line_hold, 0))
        self.connect((self.nrz_shift, 0), (self.nrz_scale, 0))
        self.connect((self.offset_binary, 0), (self.serialise, 0))
        self.connect((self.offset_remove, 0), (self.code_float, 0))
        self.connect((self.out_error, 0), (self.sqnr_rms_e, 0))
        self.connect((self.q_code, 0), (self.q_unscale, 0))
        self.connect((self.q_code, 0), (self.to_byte, 0))
        self.connect((self.q_round, 0), (self.q_code, 0))
        self.connect((self.q_scale, 0), (self.q_round, 0))
        self.connect((self.q_unscale, 0), (self.dec_scope, 0))
        self.connect((self.reconstruct, 0), (self.vol, 0))
        self.connect((self.serialise, 0), (self.bit_compare, 0))
        self.connect((self.serialise, 0), (self.bits_float, 0))
        self.connect((self.slicer, 0), (self.bit_compare, 1))
        self.connect((self.slicer, 0), (self.deserialise, 0))
        self.connect((self.sqnr_log_e, 0), (self.sqnr_sub, 1))
        self.connect((self.sqnr_log_s, 0), (self.sqnr_sub, 0))
        self.connect((self.sqnr_rms_e, 0), (self.sqnr_log_e, 0))
        self.connect((self.sqnr_rms_s, 0), (self.sqnr_log_s, 0))
        self.connect((self.sqnr_sub, 0), (self.sqnr_num, 0))
        self.connect((self.to_byte, 0), (self.offset_binary, 0))
        self.connect((self.tone, 0), (self.out_error, 1))
        self.connect((self.tone, 0), (self.q_scale, 0))
        self.connect((self.tone, 0), (self.sqnr_rms_s, 0))
        self.connect((self.vol, 0), (self.audio_out, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_pcm_link")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_n_bits(self):
        return self.n_bits

    def set_n_bits(self, n_bits):
        self.n_bits = n_bits
        self.set_bit_rate(self.fs*self.n_bits)
        self.dec_unscale.set_k((2.0**(1 - self.n_bits)))
        self.offset_binary.set_k((2**(self.n_bits - 1)))
        self.offset_remove.set_k((256 - 2**(self.n_bits - 1)))
        self.q_scale.set_k((2**(self.n_bits - 1)))
        self.q_unscale.set_k((2.0**(1 - self.n_bits)))

    def get_fs(self):
        return self.fs

    def set_fs(self, fs):
        self.fs = fs
        self.set_bit_rate(self.fs*self.n_bits)
        self.dec_scope.set_samp_rate(self.fs)
        self.hold.set_interpolation((int(48000/self.fs)))
        self.reconstruct.set_taps(firdes.low_pass(1, 48000, (0.45*self.fs), (0.1*self.fs), window.WIN_HAMMING, 6.76))
        self.tone.set_sampling_freq(self.fs)

    def get_sps(self):
        return self.sps

    def set_sps(self, sps):
        self.sps = sps
        self.set_line_rate(self.bit_rate*self.sps)
        self.bit_sampler.set_offset((self.sps//2))
        self.bit_sampler.set_n(self.sps)
        self.eye.set_samp_per_symbol(self.sps)
        self.line_hold.set_interpolation(self.sps)

    def get_bit_rate(self):
        return self.bit_rate

    def set_bit_rate(self, bit_rate):
        self.bit_rate = bit_rate
        self.set_line_rate(self.bit_rate*self.sps)

    def get_volume(self):
        return self.volume

    def set_volume(self, volume):
        self.volume = volume
        self.vol.set_k(self.volume)

    def get_noise_amp(self):
        return self.noise_amp

    def set_noise_amp(self, noise_amp):
        self.noise_amp = noise_amp
        self.noise.set_amplitude(self.noise_amp)

    def get_line_rate(self):
        return self.line_rate

    def set_line_rate(self, line_rate):
        self.line_rate = line_rate
        self.eye.set_samp_rate(self.line_rate)
        self.eye_channel.set_taps(firdes.low_pass(1, self.line_rate, self.chan_bw, (self.chan_bw/4), window.WIN_HAMMING, 6.76))
        self.line_scope.set_samp_rate(self.line_rate)
        self.line_spec.set_frequency_range(0, self.line_rate)

    def get_f_m(self):
        return self.f_m

    def set_f_m(self, f_m):
        self.f_m = f_m
        self.tone.set_frequency(self.f_m)

    def get_chan_bw(self):
        return self.chan_bw

    def set_chan_bw(self, chan_bw):
        self.chan_bw = chan_bw
        self.eye_channel.set_taps(firdes.low_pass(1, self.line_rate, self.chan_bw, (self.chan_bw/4), window.WIN_HAMMING, 6.76))

    def get_a_m(self):
        return self.a_m

    def set_a_m(self, a_m):
        self.a_m = a_m
        self.tone.set_amplitude(self.a_m)




def main(top_block_cls=lab04_pcm_link, options=None):

    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    tb.start()
    tb.flowgraph_started.set()

    tb.show()

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        Qt.QApplication.quit()

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)

    qapp.exec_()

if __name__ == '__main__':
    main()
