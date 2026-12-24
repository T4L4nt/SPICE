import unittest
from unittest.mock import patch
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project.core import SelectiveFrequenceEditor
from project.utils.pipeline_hijack import run_img2img_with_editor


class DummyPipe:
    class VAE:
        def encode(self, image):
            return image * 2

    def __init__(self):
        self.vae = self.VAE()
        self._captured = None

    def prepare_latents(self, image, strength=0.8, **kwargs):
        return self.vae.encode(image)

    def __call__(self, prompt, image, strength=0.8, **kwargs):
        latents = self.prepare_latents(image=image, strength=strength, **kwargs)
        self._captured = latents
        return {"images": [latents]}


class _AddOneEditor:
    def __call__(self, z):
        return z + 1


class TestBasicHijack(unittest.TestCase):
    def test_editor_injected_between_encode_and_unet(self):
        pipe = DummyPipe()
        editor = SelectiveFrequenceEditor(strength=1.0, radius_low=2, radius_mid=4)
        with patch.object(pipe.vae, "encode", wraps=pipe.vae.encode) as enc:
            out = run_img2img_with_editor(
                pipe, prompt="p", image=torch.ones(1, 4, 64, 64), editor=editor, strength=0.8
            )
        self.assertTrue(enc.called)
        self.assertEqual(tuple(out["images"][0].shape), (1, 4, 64, 64))
        self.assertTrue(torch.isfinite(out["images"][0]).all())

    def test_repeated_run_does_not_stack_hijack(self):
        pipe = DummyPipe()
        image = torch.ones(1, 4, 64, 64)
        editor = _AddOneEditor()
        out1 = run_img2img_with_editor(pipe, prompt="p", image=image, editor=editor, strength=0.8)
        out2 = run_img2img_with_editor(pipe, prompt="p", image=image, editor=editor, strength=0.8)
        expected = image * 2 + 1
        self.assertTrue(torch.allclose(out1["images"][0], expected))
        self.assertTrue(torch.allclose(out2["images"][0], expected))


if __name__ == "__main__":
    unittest.main()
