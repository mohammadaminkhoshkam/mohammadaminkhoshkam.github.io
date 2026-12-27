#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: SDR Lab 04 - companding: uniform, u-law and A-law
# Author: SDR Lab
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from PyQt5 import QtCore
from gnuradio import analog
from gnuradio import blocks
from gnuradio import gr
from gnuradio.filter import firdes
from gnuradio.fft import window
import sys
import signal
from PyQt5 import Qt
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
from gnuradio import vocoder
import sip
import threading



class lab04_compand(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "SDR Lab 04 - companding: uniform, u-law and A-law", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("SDR Lab 04 - companding: uniform, u-law and A-law")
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

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_compand")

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
        self.level_db = level_db = -20
        self.fs = fs = 8000
        self.f_m = f_m = 997

        ##################################################
        # Blocks
        ##################################################

        self._level_db_range = qtgui.Range(-120, 0, 1, -20, 200)
        self._level_db_win = qtgui.RangeWidget(self._level_db_range, self.set_level_db, "Tone level (dBFS)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._level_db_win)
        self._f_m_range = qtgui.Range(50, 3400, 1, 997, 200)
        self._f_m_win = qtgui.RangeWidget(self._f_m_range, self.set_f_m, "Tone frequency (Hz)", "counter_slider", float, QtCore.Qt.Horizontal)
        self.top_layout.addWidget(self._f_m_win)
        self.uni_error = blocks.sub_ff(1)
        self.ulaw_float = blocks.short_to_float(1, 32767)
        self.ulaw_error = blocks.sub_ff(1)
        self.ulaw_enc = vocoder.ulaw_encode_sb()
        self.ulaw_dec = vocoder.ulaw_decode_bs()
        self.ulaw_code_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.ulaw_code_num.set_update_time(0.10)
        self.ulaw_code_num.set_title("u-law code word")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.ulaw_code_num.set_min(i, 0)
            self.ulaw_code_num.set_max(i, 255)
            self.ulaw_code_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.ulaw_code_num.set_label(i, "Data {0}".format(i))
            else:
                self.ulaw_code_num.set_label(i, labels[i])
            self.ulaw_code_num.set_unit(i, units[i])
            self.ulaw_code_num.set_factor(i, factor[i])

        self.ulaw_code_num.enable_autoscale(False)
        self._ulaw_code_num_win = sip.wrapinstance(self.ulaw_code_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._ulaw_code_num_win)
        self.ulaw_code = blocks.uchar_to_float()
        self.u8_unscale = blocks.multiply_const_ff((2.0**(1 - 8)))
        self.u8_scale = blocks.multiply_const_ff((2**(8 - 1)))
        self.u8_round = blocks.float_to_short(1, 1)
        self.u8_code = blocks.short_to_float(1, 1)
        self.tone = analog.sig_source_f(fs, analog.GR_SIN_WAVE, f_m, (0.999*10**(level_db/20)), 0, 0)
        self.to_linear16 = blocks.float_to_short(1, 32767)
        self.throttle = blocks.throttle( gr.sizeof_float*1, fs, True, 0 if "auto" == "auto" else max( int(float(0.1) * fs) if "auto" == "time" else int(0.1), 1) )
        self.sq_uni_sub = blocks.sub_ff(1)
        self.sq_uni_rms_s = blocks.rms_ff((1e-3))
        self.sq_uni_rms_e = blocks.rms_ff((1e-3))
        self.sq_uni_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.sq_uni_num.set_update_time(0.10)
        self.sq_uni_num.set_title("SQNR uniform 8 bit (dB)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['dB', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.sq_uni_num.set_min(i, 0)
            self.sq_uni_num.set_max(i, 60)
            self.sq_uni_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.sq_uni_num.set_label(i, "Data {0}".format(i))
            else:
                self.sq_uni_num.set_label(i, labels[i])
            self.sq_uni_num.set_unit(i, units[i])
            self.sq_uni_num.set_factor(i, factor[i])

        self.sq_uni_num.enable_autoscale(False)
        self._sq_uni_num_win = sip.wrapinstance(self.sq_uni_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._sq_uni_num_win)
        self.sq_uni_log_s = blocks.nlog10_ff(20, 1, 0)
        self.sq_uni_log_e = blocks.nlog10_ff(20, 1, 0)
        self.sq_ulaw_sub = blocks.sub_ff(1)
        self.sq_ulaw_rms_s = blocks.rms_ff((1e-3))
        self.sq_ulaw_rms_e = blocks.rms_ff((1e-3))
        self.sq_ulaw_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.sq_ulaw_num.set_update_time(0.10)
        self.sq_ulaw_num.set_title("SQNR u-law 8 bit (dB)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['dB', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.sq_ulaw_num.set_min(i, 0)
            self.sq_ulaw_num.set_max(i, 60)
            self.sq_ulaw_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.sq_ulaw_num.set_label(i, "Data {0}".format(i))
            else:
                self.sq_ulaw_num.set_label(i, labels[i])
            self.sq_ulaw_num.set_unit(i, units[i])
            self.sq_ulaw_num.set_factor(i, factor[i])

        self.sq_ulaw_num.enable_autoscale(False)
        self._sq_ulaw_num_win = sip.wrapinstance(self.sq_ulaw_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._sq_ulaw_num_win)
        self.sq_ulaw_log_s = blocks.nlog10_ff(20, 1, 0)
        self.sq_ulaw_log_e = blocks.nlog10_ff(20, 1, 0)
        self.sq_alaw_sub = blocks.sub_ff(1)
        self.sq_alaw_rms_s = blocks.rms_ff((1e-3))
        self.sq_alaw_rms_e = blocks.rms_ff((1e-3))
        self.sq_alaw_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.sq_alaw_num.set_update_time(0.10)
        self.sq_alaw_num.set_title("SQNR A-law 8 bit (dB)")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['dB', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.sq_alaw_num.set_min(i, 0)
            self.sq_alaw_num.set_max(i, 60)
            self.sq_alaw_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.sq_alaw_num.set_label(i, "Data {0}".format(i))
            else:
                self.sq_alaw_num.set_label(i, labels[i])
            self.sq_alaw_num.set_unit(i, units[i])
            self.sq_alaw_num.set_factor(i, factor[i])

        self.sq_alaw_num.enable_autoscale(False)
        self._sq_alaw_num_win = sip.wrapinstance(self.sq_alaw_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._sq_alaw_num_win)
        self.sq_alaw_log_s = blocks.nlog10_ff(20, 1, 0)
        self.sq_alaw_log_e = blocks.nlog10_ff(20, 1, 0)
        self.alaw_float = blocks.short_to_float(1, 32767)
        self.alaw_error = blocks.sub_ff(1)
        self.alaw_enc = vocoder.alaw_encode_sb()
        self.alaw_dec = vocoder.alaw_decode_bs()
        self.alaw_code_num = qtgui.number_sink(
            gr.sizeof_float,
            0,
            qtgui.NUM_GRAPH_HORIZ,
            1,
            None # parent
        )
        self.alaw_code_num.set_update_time(0.10)
        self.alaw_code_num.set_title("A-law code word")

        labels = ['', '', '', '', '',
            '', '', '', '', '']
        units = ['', '', '', '', '',
            '', '', '', '', '']
        colors = [("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"),
            ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black"), ("black", "black")]
        factor = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]

        for i in range(1):
            self.alaw_code_num.set_min(i, 0)
            self.alaw_code_num.set_max(i, 255)
            self.alaw_code_num.set_color(i, colors[i][0], colors[i][1])
            if len(labels[i]) == 0:
                self.alaw_code_num.set_label(i, "Data {0}".format(i))
            else:
                self.alaw_code_num.set_label(i, labels[i])
            self.alaw_code_num.set_unit(i, units[i])
            self.alaw_code_num.set_factor(i, factor[i])

        self.alaw_code_num.enable_autoscale(False)
        self._alaw_code_num_win = sip.wrapinstance(self.alaw_code_num.qwidget(), Qt.QWidget)
        self.top_layout.addWidget(self._alaw_code_num_win)
        self.alaw_code = blocks.uchar_to_float()


        ##################################################
        # Connections
        ##################################################
        self.connect((self.alaw_code, 0), (self.alaw_code_num, 0))
        self.connect((self.alaw_dec, 0), (self.alaw_float, 0))
        self.connect((self.alaw_enc, 0), (self.alaw_code, 0))
        self.connect((self.alaw_enc, 0), (self.alaw_dec, 0))
        self.connect((self.alaw_error, 0), (self.sq_alaw_rms_e, 0))
        self.connect((self.alaw_float, 0), (self.alaw_error, 0))
        self.connect((self.sq_alaw_log_e, 0), (self.sq_alaw_sub, 1))
        self.connect((self.sq_alaw_log_s, 0), (self.sq_alaw_sub, 0))
        self.connect((self.sq_alaw_rms_e, 0), (self.sq_alaw_log_e, 0))
        self.connect((self.sq_alaw_rms_s, 0), (self.sq_alaw_log_s, 0))
        self.connect((self.sq_alaw_sub, 0), (self.sq_alaw_num, 0))
        self.connect((self.sq_ulaw_log_e, 0), (self.sq_ulaw_sub, 1))
        self.connect((self.sq_ulaw_log_s, 0), (self.sq_ulaw_sub, 0))
        self.connect((self.sq_ulaw_rms_e, 0), (self.sq_ulaw_log_e, 0))
        self.connect((self.sq_ulaw_rms_s, 0), (self.sq_ulaw_log_s, 0))
        self.connect((self.sq_ulaw_sub, 0), (self.sq_ulaw_num, 0))
        self.connect((self.sq_uni_log_e, 0), (self.sq_uni_sub, 1))
        self.connect((self.sq_uni_log_s, 0), (self.sq_uni_sub, 0))
        self.connect((self.sq_uni_rms_e, 0), (self.sq_uni_log_e, 0))
        self.connect((self.sq_uni_rms_s, 0), (self.sq_uni_log_s, 0))
        self.connect((self.sq_uni_sub, 0), (self.sq_uni_num, 0))
        self.connect((self.throttle, 0), (self.alaw_error, 1))
        self.connect((self.throttle, 0), (self.sq_alaw_rms_s, 0))
        self.connect((self.throttle, 0), (self.sq_ulaw_rms_s, 0))
        self.connect((self.throttle, 0), (self.sq_uni_rms_s, 0))
        self.connect((self.throttle, 0), (self.to_linear16, 0))
        self.connect((self.throttle, 0), (self.u8_scale, 0))
        self.connect((self.throttle, 0), (self.ulaw_error, 1))
        self.connect((self.throttle, 0), (self.uni_error, 1))
        self.connect((self.to_linear16, 0), (self.alaw_enc, 0))
        self.connect((self.to_linear16, 0), (self.ulaw_enc, 0))
        self.connect((self.tone, 0), (self.throttle, 0))
        self.connect((self.u8_code, 0), (self.u8_unscale, 0))
        self.connect((self.u8_round, 0), (self.u8_code, 0))
        self.connect((self.u8_scale, 0), (self.u8_round, 0))
        self.connect((self.u8_unscale, 0), (self.uni_error, 0))
        self.connect((self.ulaw_code, 0), (self.ulaw_code_num, 0))
        self.connect((self.ulaw_dec, 0), (self.ulaw_float, 0))
        self.connect((self.ulaw_enc, 0), (self.ulaw_code, 0))
        self.connect((self.ulaw_enc, 0), (self.ulaw_dec, 0))
        self.connect((self.ulaw_error, 0), (self.sq_ulaw_rms_e, 0))
        self.connect((self.ulaw_float, 0), (self.ulaw_error, 0))
        self.connect((self.uni_error, 0), (self.sq_uni_rms_e, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab04_compand")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_level_db(self):
        return self.level_db

    def set_level_db(self, level_db):
        self.level_db = level_db
        self.tone.set_amplitude((0.999*10**(self.level_db/20)))

    def get_fs(self):
        return self.fs

    def set_fs(self, fs):
        self.fs = fs
        self.throttle.set_sample_rate(self.fs)
        self.tone.set_sampling_freq(self.fs)

    def get_f_m(self):
        return self.f_m

    def set_f_m(self, f_m):
        self.f_m = f_m
        self.tone.set_frequency(self.f_m)




def main(top_block_cls=lab04_compand, options=None):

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
