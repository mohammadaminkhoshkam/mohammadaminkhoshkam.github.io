#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: SDR Lab 04 - PCM: sampling, quantisation and SQNR
# Author: SDR Lab
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from PyQt5 import QtCore
from PyQt5.QtCore import QObject, pyqtSlot
from gnuradio import analog
from gnuradio import audio
from gnuradio import blocks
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
import math
import sip
import threading



class lab04_pcm(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "SDR Lab 04 - PCM: sampling, quantisation and SQNR", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("SDR Lab 04 - PCM: sampling, quantisation and SQNR")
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

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_pcm")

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
        self.audio_rate = audio_rate = 48000
        self.N_dec = N_dec = 6
        self.volume = volume = 0.05
        self.n_bits = n_bits = 8
        self.fs = fs = audio_rate/N_dec
        self.f_m = f_m = 997
        self.dc = dc = 0
        self.aa_on = aa_on = 1
        self.a_m = a_m = 0.9

        ##################################################
        # Blocks
        ##################################################

        self._n_bits_range = qtgui.Range(1, 16, 1, 8, 200)
        self._n_bits_win = qtgui.RangeWidget(self._n_bits_range, self.set_n_bits, "Bits per sample n", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._n_bits_win)
        self._f_m_range = qtgui.Range(50, 20000, 1, 997, 200)
        self._f_m_win = qtgui.RangeWidget(self._f_m_range, self.set_f_m, "Tone frequency (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._f_m_win)
        self._dc_range = qtgui.Range(-1, 1, 0.001, 0, 200)
        self._dc_win = qtgui.RangeWidget(self._dc_range, self.set_dc, "DC offset", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._dc_win)
        # Create the options list
        self._aa_on_options = [1, 0]
        # Create the labels list
        self._aa_on_labels = ['On', 'Off (bypass)']
        # Create the combo box
        self._aa_on_tool_bar = Qt.QToolBar(self)
        self._aa_on_tool_bar.addWidget(Qt.QLabel("Anti-alias filter" + ": "))
        self._aa_on_combo_box = Qt.QComboBox()
        self._aa_on_tool_bar.addWidget(self._aa_on_combo_box)
        for _label in self._aa_on_labels: self._aa_on_combo_box.addItem(_label)
        self._aa_on_callback = lambda i: Qt.QMetaObject.invokeMethod(self._aa_on_combo_box, "setCurrentIndex", Qt.Q_ARG("int", self._aa_on_options.index(i)))
        self._aa_on_callback(self.aa_on)
        self._aa_on_combo_box.currentIndexChanged.connect(
            lambda i: self.set_aa_on(self._aa_on_options[i]))
        # Create the radio buttons
        self.top_layout.addWidget(self._aa_on_tool_bar)
        self._a_m_range = qtgui.Range(0, 1, 0.01, 0.9, 200)
        self._a_m_win = qtgui.RangeWidget(self._a_m_range, self.set_a_m, "Tone amplitude", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._a_m_win)
        # Create the options list
        self._N_dec_options = [6, 2, 3]
        # Create the labels list
        self._N_dec_labels = ['8 kHz', '24 kHz', '16 kHz']
        # Create the combo box
        self._N_dec_tool_bar = Qt.QToolBar(self)
        self._N_dec_tool_bar.addWidget(Qt.QLabel("Sampling rate fs" + ": "))
        self._N_dec_combo_box = Qt.QComboBox()
        self._N_dec_tool_bar.addWidget(self._N_dec_combo_box)
        for _label in self._N_dec_labels: self._N_dec_combo_box.addItem(_label)
        self._N_dec_callback = lambda i: Qt.QMetaObject.invokeMethod(self._N_dec_combo_box, "setCurrentIndex", Qt.Q_ARG("int", self._N_dec_options.index(i)))
        self._N_dec_callback(self.N_dec)
        self._N_dec_combo_box.currentIndexChanged.connect(
            lambda i: self.set_N_dec(self._N_dec_options[i]))
        # Create the radio buttons
        self.top_layout.addWidget(self._N_dec_tool_bar)
        self._volume_range = qtgui.Range(0, 1, 0.01, 0.05, 200)
        self._volume_win = qtgui.RangeWidget(self._volume_range, self.set_volume, "Volume", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._volume_win)
        self.vol = blocks.multiply_const_ff(volume)
        self.tone = analog.sig_source_f(audio_rate, analog.GR_SIN_WAVE, f_m, a_m, dc, 0)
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
        self.sqnr_num.set_title("SQNR (dB)")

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
        self.spec = qtgui.freq_sink_f(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            audio_rate, #bw
            "Held (blue) and reconstructed (red) spectrum", #name
            2,
            None # parent
        )
        self.spec.set_update_time(0.10)
        self.spec.set_y_axis((-140), 0)
        self.spec.set_y_label('Relative Gain', 'dB')
        self.spec.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.spec.enable_autoscale(False)
        self.spec.enable_grid(True)
        self.spec.set_fft_average(0.1)
        self.spec.enable_axis_labels(True)
        self.spec.enable_control_panel(True)
        self.spec.set_fft_window_normalized(False)


        self.spec.set_plot_pos_half(not True)

        labels = ['held', 'reconstructed', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(2):
            if len(labels[i]) == 0:
                self.spec.set_line_label(i, "Data {0}".format(i))
            else:
                self.spec.set_line_label(i, labels[i])
            self.spec.set_line_width(i, widths[i])
            self.spec.set_line_color(i, colors[i])
            self.spec.set_line_alpha(i, alphas[i])

        self._spec_win = sip.wrapinstance(self.spec.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._spec_win)
        self.scope = qtgui.time_sink_f(
            480, #size
            audio_rate, #samp_rate
            "Input (blue) and sample-and-hold output (red)", #name
            2, #number of inputs
            None # parent
        )
        self.scope.set_update_time(0.10)
        self.scope.set_y_axis(-1.2, 1.2)

        self.scope.set_y_label('Amplitude', "")

        self.scope.enable_tags(True)
        self.scope.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.scope.enable_autoscale(False)
        self.scope.enable_grid(True)
        self.scope.enable_axis_labels(True)
        self.scope.enable_control_panel(False)
        self.scope.enable_stem_plot(False)


        labels = ['input', 'quantised, held', '', 'Signal 4', 'Signal 5',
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
                self.scope.set_line_label(i, "Data {0}".format(i))
            else:
                self.scope.set_line_label(i, labels[i])
            self.scope.set_line_width(i, widths[i])
            self.scope.set_line_color(i, colors[i])
            self.scope.set_line_style(i, styles[i])
            self.scope.set_line_marker(i, markers[i])
            self.scope.set_line_alpha(i, alphas[i])

        self._scope_win = sip.wrapinstance(self.scope.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._scope_win)
        self.sampler = blocks.keep_one_in_n(gr.sizeof_float*1, N_dec)
        self.reconstruct = filter.fir_filter_fff(
            1,
            firdes.low_pass(
                1,
                audio_rate,
                (0.45*fs),
                (0.1*fs),
                window.WIN_HAMMING,
                6.76))
        self.q_unscale = blocks.multiply_const_ff((2.0**(1 - n_bits)))
        self.q_scale = blocks.multiply_const_ff((2**(n_bits - 1)))
        self.q_round = blocks.float_to_short(1, 1)
        self.q_error = blocks.sub_ff(1)
        self.q_code = blocks.short_to_float(1, 1)
        self.hold = blocks.repeat(gr.sizeof_float*1, N_dec)
        self.code_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.code_num.set_update_time(0.10)
        self.code_num.set_title("Code (integer)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.code_num.set_min(i, -32768)
            self.code_num.set_max(i, 32767)
            self.code_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.code_num.set_label(i, "Data {0}".format(i))
            else:
                self.code_num.set_label(i, labels[i])
            self.code_num.set_unit(i, units[i])
            self.code_num.set_factor(i, factor[i])

        self.code_num.enable_autoscale(False)
        self._code_num_win = sip.wrapinstance(self.code_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._code_num_win)
        self.audio_out = audio.sink(48000, '', True)
        self.anti_alias = filter.fir_filter_fff(
            1,
            firdes.low_pass(
                1,
                audio_rate,
                (0.45*fs),
                (0.1*fs),
                window.WIN_HAMMING,
                6.76))
        self.aa_select = blocks.selector(gr.sizeof_float*1,aa_on,0)
        self.aa_select.set_enabled(True)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.aa_select, 0), (self.sampler, 0))
        self.connect((self.aa_select, 0), (self.scope, 0))
        self.connect((self.anti_alias, 0), (self.aa_select, 1))
        self.connect((self.hold, 0), (self.reconstruct, 0))
        self.connect((self.hold, 0), (self.scope, 1))
        self.connect((self.hold, 0), (self.spec, 0))
        self.connect((self.q_code, 0), (self.code_num, 0))
        self.connect((self.q_code, 0), (self.q_unscale, 0))
        self.connect((self.q_error, 0), (self.sqnr_rms_e, 0))
        self.connect((self.q_round, 0), (self.q_code, 0))
        self.connect((self.q_scale, 0), (self.q_round, 0))
        self.connect((self.q_unscale, 0), (self.hold, 0))
        self.connect((self.q_unscale, 0), (self.q_error, 0))
        self.connect((self.reconstruct, 0), (self.spec, 1))
        self.connect((self.reconstruct, 0), (self.vol, 0))
        self.connect((self.sampler, 0), (self.q_error, 1))
        self.connect((self.sampler, 0), (self.q_scale, 0))
        self.connect((self.sampler, 0), (self.sqnr_rms_s, 0))
        self.connect((self.sqnr_log_e, 0), (self.sqnr_sub, 1))
        self.connect((self.sqnr_log_s, 0), (self.sqnr_sub, 0))
        self.connect((self.sqnr_rms_e, 0), (self.sqnr_log_e, 0))
        self.connect((self.sqnr_rms_s, 0), (self.sqnr_log_s, 0))
        self.connect((self.sqnr_sub, 0), (self.sqnr_num, 0))
        self.connect((self.tone, 0), (self.aa_select, 0))
        self.connect((self.tone, 0), (self.anti_alias, 0))
        self.connect((self.vol, 0), (self.audio_out, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_pcm")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_audio_rate(self):
        return self.audio_rate

    def set_audio_rate(self, audio_rate):
        self.audio_rate = audio_rate
        self.set_fs(self.audio_rate/self.N_dec)
        self.anti_alias.set_taps(firdes.low_pass(1, self.audio_rate, (0.45*self.fs), (0.1*self.fs), window.WIN_HAMMING, 6.76))
        self.reconstruct.set_taps(firdes.low_pass(1, self.audio_rate, (0.45*self.fs), (0.1*self.fs), window.WIN_HAMMING, 6.76))
        self.scope.set_samp_rate(self.audio_rate)
        self.spec.set_frequency_range(0, self.audio_rate)
        self.tone.set_sampling_freq(self.audio_rate)

    def get_N_dec(self):
        return self.N_dec

    def set_N_dec(self, N_dec):
        self.N_dec = N_dec
        self._N_dec_callback(self.N_dec)
        self.set_fs(self.audio_rate/self.N_dec)
        self.hold.set_interpolation(self.N_dec)
        self.sampler.set_n(self.N_dec)

    def get_volume(self):
        return self.volume

    def set_volume(self, volume):
        self.volume = volume
        self.vol.set_k(self.volume)

    def get_n_bits(self):
        return self.n_bits

    def set_n_bits(self, n_bits):
        self.n_bits = n_bits
        self.q_scale.set_k((2**(self.n_bits - 1)))
        self.q_unscale.set_k((2.0**(1 - self.n_bits)))

    def get_fs(self):
        return self.fs

    def set_fs(self, fs):
        self.fs = fs
        self.anti_alias.set_taps(firdes.low_pass(1, self.audio_rate, (0.45*self.fs), (0.1*self.fs), window.WIN_HAMMING, 6.76))
        self.reconstruct.set_taps(firdes.low_pass(1, self.audio_rate, (0.45*self.fs), (0.1*self.fs), window.WIN_HAMMING, 6.76))

    def get_f_m(self):
        return self.f_m

    def set_f_m(self, f_m):
        self.f_m = f_m
        self.tone.set_frequency(self.f_m)

    def get_dc(self):
        return self.dc

    def set_dc(self, dc):
        self.dc = dc
        self.tone.set_offset(self.dc)

    def get_aa_on(self):
        return self.aa_on

    def set_aa_on(self, aa_on):
        self.aa_on = aa_on
        self._aa_on_callback(self.aa_on)
        self.aa_select.set_input_index(self.aa_on)

    def get_a_m(self):
        return self.a_m

    def set_a_m(self, a_m):
        self.a_m = a_m
        self.tone.set_amplitude(self.a_m)




def main(top_block_cls=lab04_pcm, options=None):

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
