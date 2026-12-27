#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: SDR Lab 04 - PWM modulator and demodulator
# Author: SDR Lab
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from PyQt5 import QtCore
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
import sip
import threading



class lab04_pwm(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "SDR Lab 04 - PWM modulator and demodulator", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("SDR Lab 04 - PWM modulator and demodulator")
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

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_pwm")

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
        self.volume = volume = 0.05
        self.samp_rate = samp_rate = 480e3
        self.lp_cut = lp_cut = 3e3
        self.f_m = f_m = 500
        self.f_c = f_c = 8e3
        self.dc = dc = 0
        self.audio_rate = audio_rate = 48e3
        self.a_m = a_m = 0.8

        ##################################################
        # Blocks
        ##################################################

        self._lp_cut_range = qtgui.Range(500, 10e3, 100, 3e3, 200)
        self._lp_cut_win = qtgui.RangeWidget(self._lp_cut_range, self.set_lp_cut, "Demodulator cut-off (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._lp_cut_win)
        self._f_m_range = qtgui.Range(50, 5000, 10, 500, 200)
        self._f_m_win = qtgui.RangeWidget(self._f_m_range, self.set_f_m, "Message frequency (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._f_m_win)
        self._f_c_range = qtgui.Range(1e3, 40e3, 500, 8e3, 200)
        self._f_c_win = qtgui.RangeWidget(self._f_c_range, self.set_f_c, "Carrier frequency (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._f_c_win)
        self._dc_range = qtgui.Range(-1, 1, 0.01, 0, 200)
        self._dc_win = qtgui.RangeWidget(self._dc_range, self.set_dc, "Message DC offset", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._dc_win)
        self._a_m_range = qtgui.Range(0, 1.5, 0.01, 0.8, 200)
        self._a_m_win = qtgui.RangeWidget(self._a_m_range, self.set_a_m, "Message amplitude", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._a_m_win)
        self._volume_range = qtgui.Range(0, 1, 0.01, 0.05, 200)
        self._volume_win = qtgui.RangeWidget(self._volume_range, self.set_volume, "Volume", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._volume_win)
        self.vol = blocks.multiply_const_ff(volume)
        self.sinad_sub = blocks.sub_ff(1)
        self.sinad_rms_s = blocks.rms_ff((1e-3))
        self.sinad_rms_e = blocks.rms_ff((1e-3))
        self.sinad_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.sinad_num.set_update_time(0.10)
        self.sinad_num.set_title("SINAD of the recovered message (dB)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['dB', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.sinad_num.set_min(i, 0)
            self.sinad_num.set_max(i, 70)
            self.sinad_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.sinad_num.set_label(i, "Data {0}".format(i))
            else:
                self.sinad_num.set_label(i, labels[i])
            self.sinad_num.set_unit(i, units[i])
            self.sinad_num.set_factor(i, factor[i])

        self.sinad_num.enable_autoscale(False)
        self._sinad_num_win = sip.wrapinstance(self.sinad_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._sinad_num_win)
        self.sinad_log_s = blocks.nlog10_ff(20, 1, 0)
        self.sinad_log_e = blocks.nlog10_ff(20, 1, 0)
        self.scope = qtgui.time_sink_f(
            (int(4*samp_rate/f_c)), #size
            samp_rate, #samp_rate
            "Message, carrier and PWM", #name
            3, #number of inputs
            None # parent
        )
        self.scope.set_update_time(0.10)
        self.scope.set_y_axis(-1.6, 1.6)

        self.scope.set_y_label('Amplitude', "")

        self.scope.enable_tags(True)
        self.scope.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.scope.enable_autoscale(False)
        self.scope.enable_grid(True)
        self.scope.enable_axis_labels(True)
        self.scope.enable_control_panel(False)
        self.scope.enable_stem_plot(False)


        labels = ['message', 'carrier', 'PWM', 'Signal 4', 'Signal 5',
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


        for i in range(3):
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
        self.pwm_spec = qtgui.freq_sink_f(
            8192, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            samp_rate, #bw
            "PWM spectrum", #name
            1,
            None # parent
        )
        self.pwm_spec.set_update_time(0.10)
        self.pwm_spec.set_y_axis((-100), 0)
        self.pwm_spec.set_y_label('Relative Gain', 'dB')
        self.pwm_spec.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.pwm_spec.enable_autoscale(False)
        self.pwm_spec.enable_grid(True)
        self.pwm_spec.set_fft_average(0.1)
        self.pwm_spec.enable_axis_labels(True)
        self.pwm_spec.enable_control_panel(True)
        self.pwm_spec.set_fft_window_normalized(False)


        self.pwm_spec.set_plot_pos_half(not True)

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
                self.pwm_spec.set_line_label(i, "Data {0}".format(i))
            else:
                self.pwm_spec.set_line_label(i, labels[i])
            self.pwm_spec.set_line_width(i, widths[i])
            self.pwm_spec.set_line_color(i, colors[i])
            self.pwm_spec.set_line_alpha(i, alphas[i])

        self._pwm_spec_win = sip.wrapinstance(self.pwm_spec.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._pwm_spec_win)
        self.out_spec = qtgui.freq_sink_f(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            audio_rate, #bw
            "Recovered message spectrum", #name
            1,
            None # parent
        )
        self.out_spec.set_update_time(0.10)
        self.out_spec.set_y_axis((-120), 0)
        self.out_spec.set_y_label('Relative Gain', 'dB')
        self.out_spec.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.out_spec.enable_autoscale(False)
        self.out_spec.enable_grid(True)
        self.out_spec.set_fft_average(0.1)
        self.out_spec.enable_axis_labels(True)
        self.out_spec.enable_control_panel(True)
        self.out_spec.set_fft_window_normalized(False)


        self.out_spec.set_plot_pos_half(not True)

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
                self.out_spec.set_line_label(i, "Data {0}".format(i))
            else:
                self.out_spec.set_line_label(i, labels[i])
            self.out_spec.set_line_width(i, widths[i])
            self.out_spec.set_line_color(i, colors[i])
            self.out_spec.set_line_alpha(i, alphas[i])

        self._out_spec_win = sip.wrapinstance(self.out_spec.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._out_spec_win)
        self.notch = filter.fir_filter_fff(
            1,
            firdes.band_reject(
                1,
                audio_rate,
                (f_m - 0.3*f_m),
                (f_m + 0.3*f_m),
                (0.1*f_m + 20),
                window.WIN_HAMMING,
                6.76))
        self.message = analog.sig_source_f(samp_rate, analog.GR_SIN_WAVE, f_m, a_m, dc, 0)
        self.duty_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.duty_num.set_update_time(0.10)
        self.duty_num.set_title("Mean duty cycle")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.duty_num.set_min(i, 0)
            self.duty_num.set_max(i, 1)
            self.duty_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.duty_num.set_label(i, "Data {0}".format(i))
            else:
                self.duty_num.set_label(i, labels[i])
            self.duty_num.set_unit(i, units[i])
            self.duty_num.set_factor(i, factor[i])

        self.duty_num.enable_autoscale(False)
        self._duty_num_win = sip.wrapinstance(self.duty_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._duty_num_win)
        self.duty_avg = filter.single_pole_iir_filter_ff((1e-5), 1)
        self.demod_lpf = filter.fir_filter_fff(
            10,
            firdes.low_pass(
                2,
                samp_rate,
                lp_cut,
                2e3,
                window.WIN_HAMMING,
                6.76))
        self.dc_block = filter.dc_blocker_ff(1024, True)
        self.compare = blocks.sub_ff(1)
        self.comparator = blocks.threshold_ff(0, 0, 0)
        self.carrier = analog.sig_source_f(samp_rate, analog.GR_SAW_WAVE, f_c, 2, (-1), 0)
        self.audio_out = audio.sink(48000, '', True)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.carrier, 0), (self.compare, 1))
        self.connect((self.carrier, 0), (self.scope, 1))
        self.connect((self.comparator, 0), (self.demod_lpf, 0))
        self.connect((self.comparator, 0), (self.duty_avg, 0))
        self.connect((self.comparator, 0), (self.pwm_spec, 0))
        self.connect((self.comparator, 0), (self.scope, 2))
        self.connect((self.compare, 0), (self.comparator, 0))
        self.connect((self.dc_block, 0), (self.notch, 0))
        self.connect((self.dc_block, 0), (self.out_spec, 0))
        self.connect((self.dc_block, 0), (self.sinad_rms_s, 0))
        self.connect((self.dc_block, 0), (self.vol, 0))
        self.connect((self.demod_lpf, 0), (self.dc_block, 0))
        self.connect((self.duty_avg, 0), (self.duty_num, 0))
        self.connect((self.message, 0), (self.compare, 0))
        self.connect((self.message, 0), (self.scope, 0))
        self.connect((self.notch, 0), (self.sinad_rms_e, 0))
        self.connect((self.sinad_log_e, 0), (self.sinad_sub, 1))
        self.connect((self.sinad_log_s, 0), (self.sinad_sub, 0))
        self.connect((self.sinad_rms_e, 0), (self.sinad_log_e, 0))
        self.connect((self.sinad_rms_s, 0), (self.sinad_log_s, 0))
        self.connect((self.sinad_sub, 0), (self.sinad_num, 0))
        self.connect((self.vol, 0), (self.audio_out, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_pwm")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_volume(self):
        return self.volume

    def set_volume(self, volume):
        self.volume = volume
        self.vol.set_k(self.volume)

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.carrier.set_sampling_freq(self.samp_rate)
        self.demod_lpf.set_taps(firdes.low_pass(2, self.samp_rate, self.lp_cut, 2e3, window.WIN_HAMMING, 6.76))
        self.message.set_sampling_freq(self.samp_rate)
        self.pwm_spec.set_frequency_range(0, self.samp_rate)
        self.scope.set_samp_rate(self.samp_rate)

    def get_lp_cut(self):
        return self.lp_cut

    def set_lp_cut(self, lp_cut):
        self.lp_cut = lp_cut
        self.demod_lpf.set_taps(firdes.low_pass(2, self.samp_rate, self.lp_cut, 2e3, window.WIN_HAMMING, 6.76))

    def get_f_m(self):
        return self.f_m

    def set_f_m(self, f_m):
        self.f_m = f_m
        self.message.set_frequency(self.f_m)
        self.notch.set_taps(firdes.band_reject(1, self.audio_rate, (self.f_m - 0.3*self.f_m), (self.f_m + 0.3*self.f_m), (0.1*self.f_m + 20), window.WIN_HAMMING, 6.76))

    def get_f_c(self):
        return self.f_c

    def set_f_c(self, f_c):
        self.f_c = f_c
        self.carrier.set_frequency(self.f_c)

    def get_dc(self):
        return self.dc

    def set_dc(self, dc):
        self.dc = dc
        self.message.set_offset(self.dc)

    def get_audio_rate(self):
        return self.audio_rate

    def set_audio_rate(self, audio_rate):
        self.audio_rate = audio_rate
        self.notch.set_taps(firdes.band_reject(1, self.audio_rate, (self.f_m - 0.3*self.f_m), (self.f_m + 0.3*self.f_m), (0.1*self.f_m + 20), window.WIN_HAMMING, 6.76))
        self.out_spec.set_frequency_range(0, self.audio_rate)

    def get_a_m(self):
        return self.a_m

    def set_a_m(self, a_m):
        self.a_m = a_m
        self.message.set_amplitude(self.a_m)




def main(top_block_cls=lab04_pwm, options=None):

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
