"""Torque telemetry and plot data tests (no desktop required)."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from bpx_himloco.sim2sim.torque_plot import TorqueHistory, TorquePlot, TorqueWindow, envelope_indices


class TorquePlotTest(unittest.TestCase):
    def test_high_load_lines_and_readout_use_28_nm_independent_of_control_limit(self):
        for limit in (10., 30., 100.):
            for torque in (27.99, 28., -28.):
                with self.subTest(limit=limit, torque=torque):
                    window = TorqueWindow.__new__(TorqueWindow)
                    window.canvas = Mock()
                    window.canvas.winfo_width.return_value = 1360
                    window.canvas.winfo_height.return_value = 720
                    window.seconds = Mock()
                    window.seconds.get.return_value = '10'
                    window.status = Mock()
                    window.limit = limit
                    window.paused_rows = None
                    window.panels = [('fl', 'knee', 0)]
                    window.history = TorqueHistory(('fl_knee_joint',), .005)
                    window.history.append((.005, (torque,), 'walk', 0))
                    window.draw()

                    labels = {call.kwargs['text']: call for call in window.canvas.create_text.call_args_list}
                    self.assertIn('-28', labels)
                    self.assertIn('28', labels)
                    lines = [call for call in window.canvas.create_line.call_args_list if call.kwargs['dash']]
                    self.assertEqual(len(lines), 2)
                    # Reference lines remain inside the plot even with a lower control limit.
                    for line, label in zip(lines, ('-28', '28')):
                        self.assertEqual(line.args[1], labels[label].args[1])
                        self.assertGreater(line.args[1], 60)
                        self.assertLess(line.args[1], 209)
                    color = labels[f'{torque:+.2f}'].kwargs['fill']
                    self.assertEqual(color, '#ff7878' if abs(torque) >= 28 else '#49dcb1')
                    self.assertIn(f'limit = ±{limit:g} N·m', window.status.set.call_args.args[0])

    def test_history_window_reset_and_export(self):
        history = TorqueHistory(('fr_knee_joint', 'fl_hip_roll_joint'), .005)
        for t in range(41):
            history.append((t, (t, -t), 'init', 0))
        self.assertEqual(history.rows[0][0], 10)
        rows = history.visible(5)
        self.assertEqual([row[0] for row in rows], list(range(35, 41)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'torques.csv'
            history.export(path, rows)
            with path.open() as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual(float(exported[-1]['fr_knee_joint']), 40)
            self.assertEqual(float(exported[-1]['fl_hip_roll_joint']), -40)
        history.append((.005, (1, 2), 'waiting_init', 3))
        self.assertEqual(len(history.rows), 1)
        history.append((.01, (np.nan, 2), 'init', 3))
        self.assertEqual(len(history.rows), 1)

    def test_envelope_preserves_positive_negative_spikes(self):
        values = np.zeros(6000)
        values[500] = 30
        values[501] = -30
        indices = envelope_indices(values, 240)
        self.assertIn(500, indices)
        self.assertIn(501, indices)
        self.assertLessEqual(len(indices), 482)
        self.assertTrue(np.all(np.diff(indices) > 0))

    def test_window_validation(self):
        for seconds in (0, -1, 31, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                TorquePlot((), 30, .005, seconds)
