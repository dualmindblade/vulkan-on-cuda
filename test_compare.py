"""Offline regression checks for the packaged scene and its reference."""
import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from compare import compare, read

ROOT = Path(__file__).resolve().parent
CPU, GPU = ROOT / "example/cpu", ROOT / "example/cuda"


class Comparison(unittest.TestCase):
    def test_published_pair(self):
        manifest = json.loads((ROOT / "example/result.json").read_text())
        self.assertEqual(hashlib.sha256((ROOT / "dusk.wgsl").read_bytes()).hexdigest(), manifest["wgsl"])
        result = compare(CPU, GPU, layers=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["frames"], manifest["frames"])
        self.assertEqual(result["frames"]["color.png"]["differing_pixels"], 3)
        self.assertEqual(result["frames"]["color.png"]["max_channel"], 1)
        self.assertEqual(result["frames"]["material.png"]["max_channel"], 0)

    def test_driver_in_both_runs_is_pinned_by_the_launcher(self):
        # Check the recipe offline without importing the optional Modal client.
        script = ast.parse((ROOT / "modal_demo.py").read_text())
        pins = {node.targets[0].id: node.value.value for node in script.body
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)}
        for name, layers in (("result", True), ("single-target", False)):
            report = json.loads((ROOT / f"example/{name}.json").read_text())
            self.assertTrue(report["passed"])
            self.assertIs(report["layers"], layers)
            self.assertEqual(report["driver_commit"], pins["DRIVER"])
            self.assertEqual(report["driver_source_tree"], pins["SOURCE_TREE"])
            self.assertEqual(report["wgsl"], hashlib.sha256((ROOT / "dusk.wgsl").read_bytes()).hexdigest())

    def test_original_single_target_color(self):
        single = json.loads((ROOT / "example/single-target.json").read_text())
        self.assertEqual(compare(CPU, GPU)["frames"], single["frames"])

    def test_reject_cpu_fallback(self):
        with self.assertRaisesRegex(ValueError, "cudavk"):
            compare(CPU, CPU)

    def test_reject_incomplete_frame_and_missing_second_target(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "adapter.json").write_bytes((GPU / "adapter.json").read_bytes())
            (path / "color.png").write_bytes((GPU / "color.png").read_bytes())
            with self.assertRaises(FileNotFoundError):
                compare(CPU, path, layers=True)
            with Image.open(GPU / "color.png") as picture:
                picture.putpixel((0, 0), (0, 0, 0, 0))
                picture.save(path / "color.png")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                compare(CPU, path)

    def test_local_error_survives_global_average(self):
        reference = read(CPU, "color.png", "llvmpipe")
        altered = reference.copy()
        altered[:16, :16] = 255
        with patch("compare.read", side_effect=[reference, altered]):
            result = compare(CPU, GPU)
        self.assertLess(result["frames"]["color.png"]["mean_abs_rgb"], 0.25)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
