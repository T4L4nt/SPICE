import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

from project.pipelines.img2img import run_from_config


class _DummyResult:
    def __init__(self, image):
        self.images = [image]


class _DummyPipe:
    class _Scheduler:
        config = {}

    def __init__(self):
        self.scheduler = self._Scheduler()

    def to(self, *_):
        return self

    def prepare_latents(self, image, **_):
        return image

    def __call__(self, **kwargs):
        return _DummyResult(kwargs["image"])


class TestImg2ImgPipeline(unittest.TestCase):
    def test_run_from_config_saves_output(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "models").mkdir()
            (root / "outputs").mkdir()
            image_path = root / "content.jpg"
            Image.new("RGB", (64, 64), (255, 255, 255)).save(image_path)
            cfg = {
                "pipeline": {
                    "model_path": "models/v1-5-pruned-emaonly.safetensors",
                    "original_config": "models/v1-inference.yaml",
                    "sampler": "dpmpp_2m_karras",
                    "input_image": "content.jpg",
                    "output_dir": "outputs",
                    "output_name": "img2img_result.png",
                    "prompt": "p",
                    "negative_prompt": "",
                    "strength": 0.8,
                    "guidance_scale": 7.5,
                    "num_inference_steps": 1,
                    "seed": 1,
                    "width": 64,
                    "height": 64,
                    "device": "cpu",
                    "dtype": "fp32",
                    "editor_strength": 1.0,
                }
            }
            configs = root / "configs"
            configs.mkdir()
            cfg_path = configs / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg))
            with patch("project.pipelines.img2img.StableDiffusionImg2ImgPipeline.from_single_file", return_value=_DummyPipe()), patch(
                "project.pipelines.img2img.DPMSolverMultistepScheduler.from_config", return_value=object()
            ) as scheduler_ctor:
                out = run_from_config(str(cfg_path))
            self.assertTrue(scheduler_ctor.called)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
