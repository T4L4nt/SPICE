from argparse import ArgumentParser
from pathlib import Path
import sys

import torch
import yaml
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.core import SelectiveFrequenceEditor
from project.pipelines.img2img import _build_scheduler, _resolve, _torch_dtype
from project.utils import center_crop_resize, run_img2img_with_editor


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(image_dir: Path) -> list[Path]:
    return sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES])


def _build_editor(cfg: dict) -> SelectiveFrequenceEditor:
    return SelectiveFrequenceEditor(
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


def _restore_prepare_latents(pipe) -> None:
    original_get = getattr(pipe, "_spice_prepare_latents_original", None)
    if original_get is not None:
        pipe.prepare_latents = original_get


def generate_spice(
    config_path: str = "configs/config.yaml",
    input_dir: str = "data/inputs",
    output_dir: str | None = None,
    count: int | None = None,
) -> tuple[int, Path]:
    cfg_file = Path(config_path).resolve()
    root = cfg_file.parent.parent
    cfg = yaml.safe_load(cfg_file.read_text())["pipeline"]

    width = int(cfg["width"])
    height = int(cfg["height"])
    if (width, height) != (512, 512):
        raise ValueError("SelectiveFrequenceEditor currently expects 512x512 input resolution")

    image_dir = _resolve(root, input_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"input directory not found: {image_dir}")

    candidates = _list_images(image_dir)
    if count is not None:
        if count <= 0:
            raise ValueError("count must be positive when provided")
        if len(candidates) < count:
            raise ValueError(f"requested {count} images but only found {len(candidates)} in {image_dir}")
        candidates = candidates[:count]

    device = cfg["device"]
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("config requests cuda but CUDA is not available")
    dtype = _torch_dtype(cfg["dtype"])

    pipe = StableDiffusionImg2ImgPipeline.from_single_file(
        str(_resolve(root, cfg["model_path"])),
        original_config=str(_resolve(root, cfg["original_config"])),
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = _build_scheduler(pipe, cfg.get("sampler", "dpmpp_2m_karras"))
    editor = _build_editor(cfg)

    target_dir = Path(output_dir) if output_dir else (root / "outputs" / "spice")
    target_dir = target_dir if target_dir.is_absolute() else root / target_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["seed"])
    generated = 0
    for idx, src in enumerate(candidates):
        image = center_crop_resize(Image.open(src).convert("RGB"), width, height)
        kwargs = {
            "prompt": cfg["prompt"],
            "image": image,
            "strength": float(cfg["strength"]),
            "negative_prompt": cfg["negative_prompt"],
            "guidance_scale": float(cfg["guidance_scale"]),
            "num_inference_steps": int(cfg["num_inference_steps"]),
        }
        _restore_prepare_latents(pipe)
        generator = torch.Generator(device=device).manual_seed(base_seed + idx)
        with torch.no_grad():
            spice_img = run_img2img_with_editor(pipe, editor=editor, generator=generator, **kwargs).images[0]
        spice_img.save(target_dir / f"{src.stem}.png")
        generated += 1

    return generated, target_dir


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate SPICE img2img results for an image directory.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input-dir", default="data/inputs")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--count", type=int, default=None)
    args = parser.parse_args()

    generated_count, output_path = generate_spice(
        config_path=args.config,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        count=args.count,
    )
    print(f"generated: {generated_count} images -> {output_path}")
