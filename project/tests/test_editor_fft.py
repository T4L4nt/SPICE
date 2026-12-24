import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project.core import SelectiveFrequenceEditor


class TestEditorFFT(unittest.TestCase):
    def test_structure_and_style_modes_change_frequency_bands(self):
        editor = SelectiveFrequenceEditor(
            strength=1.0,
            radius_low=3,
            radius_mid=8,
            transition_width=1.0,
            structure_alpha=0.3,
            style_beta=0.5,
        )
        z = torch.randn(1, 4, 64, 64)
        out = editor(z)
        self.assertEqual(tuple(out.shape), tuple(z.shape))
        self.assertFalse(torch.allclose(out[:, 2], z[:, 2]))
        self.assertTrue(torch.isfinite(out).all())

    def test_zero_blend_keeps_identity(self):
        editor = SelectiveFrequenceEditor(structure_alpha=0.0, style_beta=0.0)
        z = torch.randn(1, 4, 64, 64)
        out = editor(z)
        self.assertTrue(torch.allclose(out, z))

    def test_invalid_window_config_raises(self):
        with self.assertRaises(ValueError):
            SelectiveFrequenceEditor(window_type="invalid")
        with self.assertRaises(ValueError):
            SelectiveFrequenceEditor(window_alpha=1.5)

    def test_non_64_latent_raises(self):
        editor = SelectiveFrequenceEditor()
        z = torch.randn(1, 4, 32, 32)
        with self.assertRaises(ValueError):
            editor(z)

    def test_adaptive_strength_reduces_edit_on_complex_structure(self):
        torch.manual_seed(0)
        style = torch.randn(1, 2, 64, 64)
        z_smooth = torch.zeros(1, 4, 64, 64)
        z_smooth[:, 2:4] = style
        z_complex = z_smooth.clone()
        z_complex[:, 0:2] = torch.randn(1, 2, 64, 64)
        editor = SelectiveFrequenceEditor(
            strength=1.0,
            style_beta=0.6,
            structure_channels=(),
            style_channels=(2, 3),
            adaptive_strength=True,
            adaptive_target_hf_ratio=0.22,
            adaptive_min_scale=0.5,
            adaptive_max_scale=1.5,
        )
        out_smooth = editor(z_smooth)
        out_complex = editor(z_complex)
        delta_smooth = (out_smooth[:, 2:4] - z_smooth[:, 2:4]).abs().mean().item()
        delta_complex = (out_complex[:, 2:4] - z_complex[:, 2:4]).abs().mean().item()
        self.assertGreater(delta_smooth, delta_complex)

    def test_invalid_adaptive_config_raises(self):
        with self.assertRaises(ValueError):
            SelectiveFrequenceEditor(adaptive_target_hf_ratio=0.0)
        with self.assertRaises(ValueError):
            SelectiveFrequenceEditor(adaptive_min_scale=0.0)
        with self.assertRaises(ValueError):
            SelectiveFrequenceEditor(adaptive_min_scale=1.2, adaptive_max_scale=1.1)
        with self.assertRaises(ValueError):
            SelectiveFrequenceEditor(adaptive_strength=True, adaptive_structure_channels=())


if __name__ == "__main__":
    unittest.main()
