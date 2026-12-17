"""不导入 Isaac Lab 或 MuJoCo 的工作区检查。"""
from pathlib import Path
import unittest

from bpx_himloco.assets import BPX_MJCF, BPX_URDF, BPX_USD
from bpx_himloco.paths import ASSETS_DIR, PROJECT_ROOT
from bpx_himloco.validation import check_project


class WorkspaceTest(unittest.TestCase):
    def test_resources(self):
        self.assertEqual(PROJECT_ROOT, Path(__file__).resolve().parents[2])
        self.assertEqual(check_project().suffix, ".onnx")
        for path in (BPX_MJCF, BPX_URDF, BPX_USD):
            relative = path.relative_to(ASSETS_DIR / "robots/bpx")
            self.assertTrue(path.samefile(ASSETS_DIR / relative))
