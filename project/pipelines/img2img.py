from pathlib import Path
import sys

import torch
import yaml
from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project.core import SelectiveFrequenceEditor
from project.utils import center_crop_resize, run_img2img_with_editor


def _torch_dtype(name: str):
    return torch.float16 if name == "fp16" else torch.float32


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def _build_scheduler(pipe, name: str):
    schedulers = {
        "dpmpp_2m_karras": lambda c: DPMSolverMultistepScheduler.from_config(c, algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=True),
        "euler": EulerDiscreteScheduler.from_config,
        "euler_a": EulerAncestralDiscreteScheduler.from_config,
    }
    key = (name or "dpmpp_2m_karras").lower()
    if key not in schedulers:
        raise ValueError(f"unsupported sampler: {name}")
    return schedulers[key](pipe.scheduler.config)


def run_from_config(config_path="configs/config.yaml"):
    config_file = Path(config_path).resolve()
    root = config_file.parent.parent
    cfg = yaml.safe_load(config_file.read_text())["pipeline"]
    device, dtype = cfg["device"], _torch_dtype(cfg["dtype"])
    pipe = StableDiffusionImg2ImgPipeline.from_single_file(
        str(_resolve(root, cfg["model_path"])),
        original_config=str(_resolve(root, cfg["original_config"])),
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = _build_scheduler(pipe, cfg.get("sampler", "dpmpp_2m_karras"))
    image = center_crop_resize(
        Image.open(_resolve(root, cfg["input_image"])).convert("RGB"),
        int(cfg["width"]),
        int(cfg["height"]),
    )
    editor = SelectiveFrequenceEditor(
        strength=float(cfg.get("editor_strength", 1.0)),
        structure_alpha=float(cfg.get("structure_alpha", 0.2)),
        style_beta=float(cfg.get("style_beta", 0.4)),
        structure_channels=(),
        style_channels=(2, 3),
        adaptive_strength=bool(cfg.get("adaptive_strength", False)),
        adaptive_target_hf_ratio=float(cfg.get("adaptive_target_hf_ratio", 0.22)),
        adaptive_min_scale=float(cfg.get("adaptive_min_scale", 0.6)),
        adaptive_max_scale=float(cfg.get("adaptive_max_scale", 1.4)),
        adaptive_structure_channels=tuple(int(c) for c in cfg.get("adaptive_structure_channels", (0, 1))),
        radius_low=float(cfg.get("radius_low", 10.0)),
        radius_mid=float(cfg.get("radius_mid", 30.0)),
        transition_width=float(cfg.get("transition_width", 2.0)),
        use_window=bool(cfg.get("use_window", True)),
        window_type=str(cfg.get("window_type", "tukey")),
        window_alpha=float(cfg.get("window_alpha", 0.25)),
    )
    generator = torch.Generator(device=device).manual_seed(int(cfg["seed"]))
    out = run_img2img_with_editor(
        pipe,
        prompt=cfg["prompt"],
        image=image,
        editor=editor,
        strength=float(cfg["strength"]),
        negative_prompt=cfg["negative_prompt"],
        guidance_scale=float(cfg["guidance_scale"]),
        num_inference_steps=int(cfg["num_inference_steps"]),
        generator=generator,
    )
    output = _resolve(root, cfg["output_dir"]) / cfg["output_name"]
    output.parent.mkdir(parents=True, exist_ok=True)
    out.images[0].save(output)
    return output


if __name__ == "__main__":
    print(run_from_config())
