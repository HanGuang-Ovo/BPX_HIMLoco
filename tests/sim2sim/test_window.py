"""在无图形环境下检查窗口选项、暂停显示、速度绘图与队列拥塞。"""
from contextlib import redirect_stderr
import io
from queue import Full
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from bpx_himloco.sim2sim.cli import _parse_args
from bpx_himloco.sim2sim.monitor import open_monitor
from bpx_himloco.sim2sim.robot import Robot
from bpx_himloco.sim2sim.torque_plot import TorqueHistory, TorquePlot
from bpx_himloco.sim2sim.velocity_plot import VelocityPlot, VelocityWindow


class WindowTest(TestCase):
    def test_velocity_plot_and_pause(self):
        chart = VelocityPlot(.005)
        window = VelocityWindow.__new__(VelocityWindow)
        window.canvas = Mock()
        window.canvas.winfo_width.return_value = 1360
        window.canvas.winfo_height.return_value = 720
        window.history = TorqueHistory(chart.joint_names, .005)
        window.panels = window.make_panels(chart.joint_names)
        window.seconds = Mock()
        window.seconds.get.return_value = "10"
        window.status = Mock()
        window.paused_rows = None
        window.pause_button = Mock()
        window.history.append((.005, (.5, 0, 0, .3, 0, 0), "walk", 0))
        window.history.append((.010, (.5, 0, 0, .3, 0, 0), "walk", 0))
        window.toggle_pause()
        window.history.append((.015, (.5, 0, 0, .5, 0, 0), "walk", 1))
        window.draw()
        labels = [item.kwargs["text"] for item in window.canvas.create_text.call_args_list]
        self.assertTrue(any("RMSE 0.200" in label for label in labels))
        self.assertIn("0.010s", window.status.set.call_args.args[0])
        window.toggle_pause()
        window.draw()
        self.assertIn("0.015s", window.status.set.call_args.args[0])

    def test_queue_backpressure_does_not_block(self):
        chart = TorquePlot(("joint",), 30, .005)
        chart.process = Mock()
        chart.samples = Mock()
        chart.samples.put_nowait.side_effect = Full
        chart.publish(.005, [28.5], "walk")
        chart.samples.put_nowait.assert_called_once()
        chart.samples.put.assert_not_called()
        self.assertEqual(chart.dropped, 1)
        chart.process.is_alive.return_value = False
        chart.publish(.010, [29.5], "walk")
        chart.samples.put_nowait.assert_called_once()

    def test_viewer_without_tk(self):
        args = _parse_args(["example.onnx", "--viewer", "--no-overlay", "--no-follow-camera"])[1]
        with (patch("bpx_himloco.sim2sim.monitor.open_viewer") as launch,
              patch("bpx_himloco.sim2sim.torque_plot.TorquePlot") as plot,
              redirect_stderr(io.StringIO()) as log):
            plot.return_value.__enter__.side_effect = RuntimeError("Tk unavailable")
            viewer = launch.return_value.__enter__.return_value
            with open_monitor(args, Robot()) as monitor:
                self.assertIsNone(monitor.torque)
                self.assertIn("Tk unavailable", log.getvalue())
                self.assertTrue(monitor.render([0, 0, 0], np.zeros(12), "walk", "policy"))
                viewer.set_texts.assert_not_called()
                viewer.cam.lookat.__setitem__.assert_not_called()
                viewer.sync.assert_called_once()
                viewer.is_running.return_value = False
                self.assertFalse(monitor.render([0, 0, 0], np.zeros(12), "walk", "policy"))
            launch.return_value.__exit__.assert_called_once()
