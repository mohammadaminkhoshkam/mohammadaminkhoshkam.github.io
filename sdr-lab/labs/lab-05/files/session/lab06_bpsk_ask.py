#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: SDR Lab 06 - BPSK and ASK over a cabled loop-back
# Author: SDR Lab
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from PyQt5 import QtCore
from PyQt5.QtCore import QObject, pyqtSlot
from gnuradio import analog
from gnuradio import blocks
from gnuradio import digital
from gnuradio import eng_notation
from gnuradio import filter
from gnuradio.filter import firdes
from gnuradio import gr
from gnuradio.fft import window
import sys
import signal
from PyQt5 import Qt
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import iio
import cmath
import lab06_bpsk_ask_recorder as recorder  # embedded python block
import math
import sip
import threading



class lab06_bpsk_ask(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "SDR Lab 06 - BPSK and ASK over a cabled loop-back", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("SDR Lab 06 - BPSK and ASK over a cabled loop-back")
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

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab06_bpsk_ask")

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
        self.sps = sps = 10
        self.sig_db = sig_db = (-20)
        self.mod = mod = 0
        self.k_bits = k_bits = 1
        self.ebn0_db = ebn0_db = 10
        self.tx_atten = tx_atten = 50
        self.tx_amp = tx_amp = 0.5
        self.thr = thr = 0
        self.team = team = "Team-00"
        self.tau = tau = 0
        self.sym_table = sym_table = [-1, 1] if mod == 0 else [0, 1.414]
        self.span = span = 11
        self.samp_rate = samp_rate = 1e6
        self.rx_gain = rx_gain = 30
        self.rec = rec = False
        self.phase = phase = 0
        self.noise_on = noise_on = 0
        self.noise_amp = noise_amp = math.sqrt(10**(sig_db/10)*sps/(k_bits*10**(ebn0_db/10)))
        self.n_ber = n_ber = 100000
        self.f_tx = f_tx = 434.0e6
        self.diff = diff = 0
        self.det = det = 0
        self.alpha = alpha = 0.35

        ##################################################
        # Blocks
        ##################################################

        self._tx_atten_range = qtgui.Range(40, 89, 1, 50, 200)
        self._tx_atten_win = qtgui.RangeWidget(self._tx_atten_range, self.set_tx_atten, "TX attenuation (dB)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._tx_atten_win)
        self._tx_amp_range = qtgui.Range(0, 0.8, 0.01, 0.5, 200)
        self._tx_amp_win = qtgui.RangeWidget(self._tx_amp_range, self.set_tx_amp, "TX digital amplitude", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._tx_amp_win)
        self._thr_range = qtgui.Range(-1, 2, 0.05, 0, 200)
        self._thr_win = qtgui.RangeWidget(self._thr_range, self.set_thr, "Decision threshold", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._thr_win)
        self._tau_range = qtgui.Range(0, 9, 1, 0, 200)
        self._tau_win = qtgui.RangeWidget(self._tau_range, self.set_tau, "Sampling instant (sample index)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._tau_win)
        self._rx_gain_range = qtgui.Range(0, 71, 1, 30, 200)
        self._rx_gain_win = qtgui.RangeWidget(self._rx_gain_range, self.set_rx_gain, "RX gain (dB)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._rx_gain_win)
        _rec_check_box = Qt.QCheckBox("Record I/Q")
        self._rec_choices = {True: True, False: False}
        self._rec_choices_inv = dict((v,k) for k,v in self._rec_choices.items())
        self._rec_callback = lambda i: Qt.QMetaObject.invokeMethod(_rec_check_box, "setChecked", Qt.Q_ARG("bool", self._rec_choices_inv[i]))
        self._rec_callback(self.rec)
        _rec_check_box.stateChanged.connect(lambda i: self.set_rec(self._rec_choices[bool(i)]))
        self.top_layout.addWidget(_rec_check_box)
        self._phase_range = qtgui.Range(-180, 180, 1, 0, 200)
        self._phase_win = qtgui.RangeWidget(self._phase_range, self.set_phase, "Receiver phase rotation (deg)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._phase_win)
        self._f_tx_range = qtgui.Range(325e6, 3800e6, 1e6, 434.0e6, 200)
        self._f_tx_win = qtgui.RangeWidget(self._f_tx_range, self.set_f_tx, "Carrier frequency (Hz)", "counter", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._f_tx_win)
        # Create the options list
        self._diff_options = [0, 1]
        # Create the labels list
        self._diff_labels = ['Off', 'On']
        # Create the combo box
        self._diff_tool_bar = Qt.QToolBar(self)
        self._diff_tool_bar.addWidget(Qt.QLabel("Differential coding" + ": "))
        self._diff_combo_box = Qt.QComboBox()
        self._diff_tool_bar.addWidget(self._diff_combo_box)
        for _label in self._diff_labels: self._diff_combo_box.addItem(_label)
        self._diff_callback = lambda i: Qt.QMetaObject.invokeMethod(self._diff_combo_box, "setCurrentIndex", Qt.Q_ARG("int", self._diff_options.index(i)))
        self._diff_callback(self.diff)
        self._diff_combo_box.currentIndexChanged.connect(
            lambda i: self.set_diff(self._diff_options[i]))
        # Create the radio buttons
        self.top_layout.addWidget(self._diff_tool_bar)
        # Create the options list
        self._det_options = [0, 1]
        # Create the labels list
        self._det_labels = ['Coherent (real part)', 'Envelope (magnitude)']
        # Create the combo box
        self._det_tool_bar = Qt.QToolBar(self)
        self._det_tool_bar.addWidget(Qt.QLabel("ASK detector" + ": "))
        self._det_combo_box = Qt.QComboBox()
        self._det_tool_bar.addWidget(self._det_combo_box)
        for _label in self._det_labels: self._det_combo_box.addItem(_label)
        self._det_callback = lambda i: Qt.QMetaObject.invokeMethod(self._det_combo_box, "setCurrentIndex", Qt.Q_ARG("int", self._det_options.index(i)))
        self._det_callback(self.det)
        self._det_combo_box.currentIndexChanged.connect(
            lambda i: self.set_det(self._det_options[i]))
        # Create the radio buttons
        self.top_layout.addWidget(self._det_tool_bar)
        self.zeros = blocks.vector_source_b([0], True, 1, [])
        self.tx_level = blocks.multiply_const_cc(tx_amp)
        self.tx_diff_select = blocks.selector(gr.sizeof_char*1,diff,0)
        self.tx_diff_select.set_enabled(True)
        self.to_symbols = digital.chunks_to_symbols_bc(sym_table, 1)
        self.to_rate = blocks.multiply_const_ff((1.0/n_ber))
        self.to_bit = blocks.float_to_char(1, 1)
        self.symbol_sampler = blocks.keep_m_in_n(gr.sizeof_gr_complex, 1, sps, int(tau))
        self.slicer = blocks.threshold_ff(thr, thr, 0)
        self._sig_db_tool_bar = Qt.QToolBar(self)
        self._sig_db_tool_bar.addWidget(Qt.QLabel("Measured RX level without noise (dBFS)" + ": "))
        self._sig_db_line_edit = Qt.QLineEdit(str(self.sig_db))
        self._sig_db_tool_bar.addWidget(self._sig_db_line_edit)
        self._sig_db_line_edit.editingFinished.connect(
            lambda: self.set_sig_db(eng_notation.str_to_num(str(self._sig_db_line_edit.text()))))
        self.top_layout.addWidget(self._sig_db_tool_bar)
        self.rxlvl_rms = blocks.rms_cf((1e-4))
        self.rxlvl_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.rxlvl_num.set_update_time(0.10)
        self.rxlvl_num.set_title("RX level (dBFS)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['dB', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.rxlvl_num.set_min(i, -100)
            self.rxlvl_num.set_max(i, 0)
            self.rxlvl_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.rxlvl_num.set_label(i, "Data {0}".format(i))
            else:
                self.rxlvl_num.set_label(i, labels[i])
            self.rxlvl_num.set_unit(i, units[i])
            self.rxlvl_num.set_factor(i, factor[i])

        self.rxlvl_num.enable_autoscale(False)
        self._rxlvl_num_win = sip.wrapinstance(self.rxlvl_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._rxlvl_num_win)
        self.rxlvl_log = blocks.nlog10_ff(20, 1, 0)
        self.rx_spec = qtgui.freq_sink_c(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            samp_rate, #bw
            "Received spectrum", #name
            1,
            None # parent
        )
        self.rx_spec.set_update_time(0.10)
        self.rx_spec.set_y_axis((-140), 0)
        self.rx_spec.set_y_label('Relative Gain', 'dB')
        self.rx_spec.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.rx_spec.enable_autoscale(False)
        self.rx_spec.enable_grid(True)
        self.rx_spec.set_fft_average(0.1)
        self.rx_spec.enable_axis_labels(True)
        self.rx_spec.enable_control_panel(True)
        self.rx_spec.set_fft_window_normalized(False)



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
                self.rx_spec.set_line_label(i, "Data {0}".format(i))
            else:
                self.rx_spec.set_line_label(i, labels[i])
            self.rx_spec.set_line_width(i, widths[i])
            self.rx_spec.set_line_color(i, colors[i])
            self.rx_spec.set_line_alpha(i, alphas[i])

        self._rx_spec_win = sip.wrapinstance(self.rx_spec.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._rx_spec_win)
        self.rx_diff_select = blocks.selector(gr.sizeof_char*1,diff,0)
        self.rx_diff_select.set_enabled(True)
        self.rrc_tx = filter.interp_fir_filter_ccf(
            sps,
            firdes.root_raised_cosine(
                sps,
                samp_rate,
                (samp_rate/sps),
                alpha,
                (span*sps + 1)))
        self.rrc_rx = filter.fir_filter_ccf(
            1,
            firdes.root_raised_cosine(
                1,
                samp_rate,
                (samp_rate/sps),
                alpha,
                (span*sps + 1)))
        self.recorder = recorder.blk(team=team, lab=6, fc=f_tx, fs=samp_rate, gain=rx_gain, record=rec, max_seconds=5.0, folder='.')
        self.real_part = blocks.complex_to_real(1)
        self.prbs_check = digital.descrambler_bb(0x4001, 0x7F, 14)
        self.prbs = digital.scrambler_bb(0x4001, 0x7F, 14)
        self.pluto_tx = iio.fmcomms2_sink_fc32('' if '' else iio.get_pluto_uri(), [True, True], 32768, False)
        self.pluto_tx.set_len_tag_key('')
        self.pluto_tx.set_bandwidth(int(samp_rate))
        self.pluto_tx.set_frequency(int(f_tx))
        self.pluto_tx.set_samplerate(int(samp_rate))
        self.pluto_tx.set_attenuation(0, tx_atten)
        self.pluto_tx.set_filter_params('Auto', '', 0, 0)
        self.pluto_rx = iio.fmcomms2_source_fc32('' if '' else iio.get_pluto_uri(), [True, True], 32768)
        self.pluto_rx.set_len_tag_key('')
        self.pluto_rx.set_frequency(int(f_tx))
        self.pluto_rx.set_samplerate(int(samp_rate))
        self.pluto_rx.set_gain_mode(0, 'manual')
        self.pluto_rx.set_gain(0, rx_gain)
        self.pluto_rx.set_quadrature(True)
        self.pluto_rx.set_rfdc(True)
        self.pluto_rx.set_bbdc(True)
        self.pluto_rx.set_filter_params('Auto', '', 0, 0)
        self.phase_rot = blocks.multiply_const_cc(cmath.exp(-1j*math.radians(phase)))
        # Create the options list
        self._noise_on_options = [0, 1]
        # Create the labels list
        self._noise_on_labels = ['Off', 'On']
        # Create the combo box
        self._noise_on_tool_bar = Qt.QToolBar(self)
        self._noise_on_tool_bar.addWidget(Qt.QLabel("Injected noise" + ": "))
        self._noise_on_combo_box = Qt.QComboBox()
        self._noise_on_tool_bar.addWidget(self._noise_on_combo_box)
        for _label in self._noise_on_labels: self._noise_on_combo_box.addItem(_label)
        self._noise_on_callback = lambda i: Qt.QMetaObject.invokeMethod(self._noise_on_combo_box, "setCurrentIndex", Qt.Q_ARG("int", self._noise_on_options.index(i)))
        self._noise_on_callback(self.noise_on)
        self._noise_on_combo_box.currentIndexChanged.connect(
            lambda i: self.set_noise_on(self._noise_on_options[i]))
        # Create the radio buttons
        self.top_layout.addWidget(self._noise_on_tool_bar)
        self.noise = analog.noise_source_c(analog.GR_GAUSSIAN, (noise_on*noise_amp), 0)
        # Create the options list
        self._mod_options = [0, 1]
        # Create the labels list
        self._mod_labels = ['BPSK', 'ASK (on-off)']
        # Create the combo box
        self._mod_tool_bar = Qt.QToolBar(self)
        self._mod_tool_bar.addWidget(Qt.QLabel("Modulation" + ": "))
        self._mod_combo_box = Qt.QComboBox()
        self._mod_tool_bar.addWidget(self._mod_combo_box)
        for _label in self._mod_labels: self._mod_combo_box.addItem(_label)
        self._mod_callback = lambda i: Qt.QMetaObject.invokeMethod(self._mod_combo_box, "setCurrentIndex", Qt.Q_ARG("int", self._mod_options.index(i)))
        self._mod_callback(self.mod)
        self._mod_combo_box.currentIndexChanged.connect(
            lambda i: self.set_mod(self._mod_options[i]))
        # Create the radio buttons
        self.top_layout.addWidget(self._mod_tool_bar)
        self.metric_hist = qtgui.histogram_sink_f(
            4096,
            100,
            (-2.5),
            2.5,
            "Decision variable (histogram)",
            1,
            None # parent
        )

        self.metric_hist.set_update_time(0.20)
        self.metric_hist.enable_autoscale(True)
        self.metric_hist.enable_accumulate(False)
        self.metric_hist.enable_grid(True)
        self.metric_hist.enable_axis_labels(True)


        labels = ['', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers= [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.metric_hist.set_line_label(i, "Data {0}".format(i))
            else:
                self.metric_hist.set_line_label(i, labels[i])
            self.metric_hist.set_line_width(i, widths[i])
            self.metric_hist.set_line_color(i, colors[i])
            self.metric_hist.set_line_style(i, styles[i])
            self.metric_hist.set_line_marker(i, markers[i])
            self.metric_hist.set_line_alpha(i, alphas[i])

        self._metric_hist_win = sip.wrapinstance(self.metric_hist.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._metric_hist_win)
        self.level_agc = analog.agc_cc((1e-3), 1.0, 1.0, 65536)
        self.errors_float = blocks.char_to_float(1, 1)
        self.error_count = blocks.integrate_ff(n_ber, 1)
        self.envelope = blocks.complex_to_mag(1)
        self._ebn0_db_range = qtgui.Range(0, 20, 0.5, 10, 200)
        self._ebn0_db_win = qtgui.RangeWidget(self._ebn0_db_range, self.set_ebn0_db, "Eb/N0 of the injected noise (dB)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._ebn0_db_win)
        self.diff_enc = digital.diff_encoder_bb(2, digital.DIFF_DIFFERENTIAL)
        self.diff_dec = digital.diff_decoder_bb(2, digital.DIFF_DIFFERENTIAL)
        self.det_select = blocks.selector(gr.sizeof_float*1,det,0)
        self.det_select.set_enabled(True)
        self.const = qtgui.const_sink_c(
            1024, #size
            "Constellation at the decision instants", #name
            1, #number of inputs
            None # parent
        )
        self.const.set_update_time(0.10)
        self.const.set_y_axis((-2), 2)
        self.const.set_x_axis((-2), 2)
        self.const.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, "")
        self.const.enable_autoscale(False)
        self.const.enable_grid(True)
        self.const.enable_axis_labels(True)


        labels = ['', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        styles = [0, 0, 0, 0, 0,
            0, 0, 0, 0, 0]
        markers = [0, 0, 0, 0, 0,
            0, 0, 0, 0, 0]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.const.set_line_label(i, "Data {0}".format(i))
            else:
                self.const.set_line_label(i, labels[i])
            self.const.set_line_width(i, widths[i])
            self.const.set_line_color(i, colors[i])
            self.const.set_line_style(i, styles[i])
            self.const.set_line_marker(i, markers[i])
            self.const.set_line_alpha(i, alphas[i])

        self._const_win = sip.wrapinstance(self.const.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._const_win)
        self.ber_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.ber_num.set_update_time(0.10)
        self.ber_num.set_title("BER reading (errors after the descrambler / bits)")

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
            self.ber_num.set_max(i, 1)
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
        self.add_noise = blocks.add_vcc(1)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.add_noise, 0), (self.phase_rot, 0))
        self.connect((self.det_select, 0), (self.metric_hist, 0))
        self.connect((self.det_select, 0), (self.slicer, 0))
        self.connect((self.diff_dec, 0), (self.rx_diff_select, 1))
        self.connect((self.diff_enc, 0), (self.tx_diff_select, 1))
        self.connect((self.envelope, 0), (self.det_select, 1))
        self.connect((self.error_count, 0), (self.to_rate, 0))
        self.connect((self.errors_float, 0), (self.error_count, 0))
        self.connect((self.level_agc, 0), (self.const, 0))
        self.connect((self.level_agc, 0), (self.envelope, 0))
        self.connect((self.level_agc, 0), (self.real_part, 0))
        self.connect((self.noise, 0), (self.add_noise, 1))
        self.connect((self.phase_rot, 0), (self.rrc_rx, 0))
        self.connect((self.pluto_rx, 0), (self.add_noise, 0))
        self.connect((self.pluto_rx, 0), (self.recorder, 0))
        self.connect((self.pluto_rx, 0), (self.rx_spec, 0))
        self.connect((self.pluto_rx, 0), (self.rxlvl_rms, 0))
        self.connect((self.prbs, 0), (self.diff_enc, 0))
        self.connect((self.prbs, 0), (self.tx_diff_select, 0))
        self.connect((self.prbs_check, 0), (self.errors_float, 0))
        self.connect((self.real_part, 0), (self.det_select, 0))
        self.connect((self.rrc_rx, 0), (self.symbol_sampler, 0))
        self.connect((self.rrc_tx, 0), (self.tx_level, 0))
        self.connect((self.rx_diff_select, 0), (self.prbs_check, 0))
        self.connect((self.rxlvl_log, 0), (self.rxlvl_num, 0))
        self.connect((self.rxlvl_rms, 0), (self.rxlvl_log, 0))
        self.connect((self.slicer, 0), (self.to_bit, 0))
        self.connect((self.symbol_sampler, 0), (self.level_agc, 0))
        self.connect((self.to_bit, 0), (self.diff_dec, 0))
        self.connect((self.to_bit, 0), (self.rx_diff_select, 0))
        self.connect((self.to_rate, 0), (self.ber_num, 0))
        self.connect((self.to_symbols, 0), (self.rrc_tx, 0))
        self.connect((self.tx_diff_select, 0), (self.to_symbols, 0))
        self.connect((self.tx_level, 0), (self.pluto_tx, 0))
        self.connect((self.zeros, 0), (self.prbs, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab06_bpsk_ask")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_sps(self):
        return self.sps

    def set_sps(self, sps):
        self.sps = sps
        self.set_noise_amp(math.sqrt(10**(self.sig_db/10)*self.sps/(self.k_bits*10**(self.ebn0_db/10))))
        self.rrc_rx.set_taps(firdes.root_raised_cosine(1, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))
        self.rrc_tx.set_taps(firdes.root_raised_cosine(self.sps, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))
        self.symbol_sampler.set_n(self.sps)

    def get_sig_db(self):
        return self.sig_db

    def set_sig_db(self, sig_db):
        self.sig_db = sig_db
        self.set_noise_amp(math.sqrt(10**(self.sig_db/10)*self.sps/(self.k_bits*10**(self.ebn0_db/10))))
        Qt.QMetaObject.invokeMethod(self._sig_db_line_edit, "setText", Qt.Q_ARG("QString", eng_notation.num_to_str(self.sig_db)))

    def get_mod(self):
        return self.mod

    def set_mod(self, mod):
        self.mod = mod
        self._mod_callback(self.mod)
        self.set_sym_table([-1, 1] if self.mod == 0 else [0, 1.414])

    def get_k_bits(self):
        return self.k_bits

    def set_k_bits(self, k_bits):
        self.k_bits = k_bits
        self.set_noise_amp(math.sqrt(10**(self.sig_db/10)*self.sps/(self.k_bits*10**(self.ebn0_db/10))))

    def get_ebn0_db(self):
        return self.ebn0_db

    def set_ebn0_db(self, ebn0_db):
        self.ebn0_db = ebn0_db
        self.set_noise_amp(math.sqrt(10**(self.sig_db/10)*self.sps/(self.k_bits*10**(self.ebn0_db/10))))

    def get_tx_atten(self):
        return self.tx_atten

    def set_tx_atten(self, tx_atten):
        self.tx_atten = tx_atten
        self.pluto_tx.set_attenuation(0,self.tx_atten)

    def get_tx_amp(self):
        return self.tx_amp

    def set_tx_amp(self, tx_amp):
        self.tx_amp = tx_amp
        self.tx_level.set_k(self.tx_amp)

    def get_thr(self):
        return self.thr

    def set_thr(self, thr):
        self.thr = thr
        self.slicer.set_hi(self.thr)
        self.slicer.set_lo(self.thr)

    def get_team(self):
        return self.team

    def set_team(self, team):
        self.team = team
        self.recorder.team = self.team

    def get_tau(self):
        return self.tau

    def set_tau(self, tau):
        self.tau = tau
        self.symbol_sampler.set_offset(int(self.tau))

    def get_sym_table(self):
        return self.sym_table

    def set_sym_table(self, sym_table):
        self.sym_table = sym_table
        self.to_symbols.set_symbol_table(self.sym_table)

    def get_span(self):
        return self.span

    def set_span(self, span):
        self.span = span
        self.rrc_rx.set_taps(firdes.root_raised_cosine(1, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))
        self.rrc_tx.set_taps(firdes.root_raised_cosine(self.sps, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.pluto_rx.set_samplerate(int(self.samp_rate))
        self.pluto_tx.set_bandwidth(int(self.samp_rate))
        self.pluto_tx.set_samplerate(int(self.samp_rate))
        self.recorder.fs = self.samp_rate
        self.rrc_rx.set_taps(firdes.root_raised_cosine(1, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))
        self.rrc_tx.set_taps(firdes.root_raised_cosine(self.sps, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))
        self.rx_spec.set_frequency_range(0, self.samp_rate)

    def get_rx_gain(self):
        return self.rx_gain

    def set_rx_gain(self, rx_gain):
        self.rx_gain = rx_gain
        self.pluto_rx.set_gain(0, self.rx_gain)
        self.recorder.gain = self.rx_gain

    def get_rec(self):
        return self.rec

    def set_rec(self, rec):
        self.rec = rec
        self._rec_callback(self.rec)
        self.recorder.record = self.rec

    def get_phase(self):
        return self.phase

    def set_phase(self, phase):
        self.phase = phase
        self.phase_rot.set_k(cmath.exp(-1j*math.radians(self.phase)))

    def get_noise_on(self):
        return self.noise_on

    def set_noise_on(self, noise_on):
        self.noise_on = noise_on
        self._noise_on_callback(self.noise_on)
        self.noise.set_amplitude((self.noise_on*self.noise_amp))

    def get_noise_amp(self):
        return self.noise_amp

    def set_noise_amp(self, noise_amp):
        self.noise_amp = noise_amp
        self.noise.set_amplitude((self.noise_on*self.noise_amp))

    def get_n_ber(self):
        return self.n_ber

    def set_n_ber(self, n_ber):
        self.n_ber = n_ber
        self.to_rate.set_k((1.0/self.n_ber))

    def get_f_tx(self):
        return self.f_tx

    def set_f_tx(self, f_tx):
        self.f_tx = f_tx
        self.pluto_rx.set_frequency(int(self.f_tx))
        self.pluto_tx.set_frequency(int(self.f_tx))
        self.recorder.fc = self.f_tx

    def get_diff(self):
        return self.diff

    def set_diff(self, diff):
        self.diff = diff
        self._diff_callback(self.diff)
        self.rx_diff_select.set_input_index(self.diff)
        self.tx_diff_select.set_input_index(self.diff)

    def get_det(self):
        return self.det

    def set_det(self, det):
        self.det = det
        self._det_callback(self.det)
        self.det_select.set_input_index(self.det)

    def get_alpha(self):
        return self.alpha

    def set_alpha(self, alpha):
        self.alpha = alpha
        self.rrc_rx.set_taps(firdes.root_raised_cosine(1, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))
        self.rrc_tx.set_taps(firdes.root_raised_cosine(self.sps, self.samp_rate, (self.samp_rate/self.sps), self.alpha, (self.span*self.sps + 1)))




def main(top_block_cls=lab06_bpsk_ask, options=None):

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
