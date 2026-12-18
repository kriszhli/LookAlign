"""Public inference API and command-line contract."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import lookalign


class TransferTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(121)
        self.source = rng.integers(45, 178, (84, 128, 3), dtype=np.uint8)
        self.guide = self.source + np.array([36, 15, 2], dtype=np.uint8)

    def test_identity(self):
        result = lookalign.transfer(self.source, self.source)
        np.testing.assert_array_equal(result, self.source)
        self.assertFalse(np.shares_memory(result, self.source))

    def test_color_and_strength(self):
        src = self.source.copy()
        edit = lookalign.fit(self.source, self.guide)
        np.testing.assert_array_equal(edit.apply(self.source, 0), src)
        result = edit.apply(self.source)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, src.shape)
        self.assertLess(np.abs(result.astype(float) - self.guide).mean(), 5)
        np.testing.assert_array_equal(self.source, src)
        with self.assertRaises(ValueError):
            edit.apply(src, 1.2)

    def test_reconstruction_and_protection(self):
        guide = self.guide.copy()
        guide[12:72, 15:105] = (10, 50, 190)
        mask = np.ones(self.source.shape[:2], dtype=np.float32)
        protect = mask.copy()
        protect[:, 64:] = 0
        output = lookalign.transfer(self.source, guide, repair=mask, protect=protect)
        np.testing.assert_array_equal(output[:, :64], self.source[:, :64])
        self.assertFalse(np.array_equal(output[:, 64:], self.source[:, 64:]))

    def test_invalid_inputs(self):
        for guide in [self.guide[:-1], self.guide.astype(float), self.guide[..., 0]]:
            with self.assertRaises(ValueError):
                lookalign.transfer(self.source, guide)
        for key in ("protect", "repair"):
            for mask in (np.zeros((3, 4)), np.full(self.source.shape[:2], np.nan)):
                with self.assertRaises(ValueError):
                    lookalign.transfer(self.source, self.guide, **{key: mask})

    def test_cli_matches_api_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, guide, out = [Path(tmp) / name for name in ("a.png", "b.png", "c.png")]
            Image.fromarray(self.source).save(src)
            Image.fromarray(self.guide).save(guide)
            cmd = [sys.executable, "-m", "lookalign", src, guide, out]
            subprocess.run(cmd, check=True)
            with Image.open(out) as im:
                np.testing.assert_array_equal(
                    np.asarray(im), lookalign.transfer(self.source, self.guide)
                )
                self.assertIn("icc_profile", im.info)
            before = out.read_bytes()
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, check=False).returncode, 0)
            self.assertEqual(before, out.read_bytes())
