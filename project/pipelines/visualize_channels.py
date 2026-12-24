from pathlib import Path
import sys

import torch
import yaml
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project.utils import center_crop_resize


def _torch_dtype(name: str):
    return torch.float16 if name == "fp16" else torch.float32


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def _spec_to_image(spec: torch.Tensor) -> Image.Image:
    spec = torch.log1p(spec.float())
    spec = (spec - spec.min()) / (spec.max() - spec.min() + 1e-8)
    arr = (spec * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(arr, mode="L")


def run_visualize_channels(config_path="configs/config.yaml"):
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
    img = center_crop_resize(
        Image.open(_resolve(root, cfg["input_image"])).convert("RGB"),
        int(cfg["width"]),
        int(cfg["height"]),
    )
    px = pipe.image_processor.preprocess(img).to(device=device, dtype=dtype)
    with torch.no_grad():
        z = pipe.vae.encode(px).latent_dist.sample() * pipe.vae.config.scaling_factor
    panels = []
    for c in range(min(4, z.shape[1])):
        mag = torch.abs(torch.fft.fftshift(torch.fft.fft2(z[0, c].float())))
        panels.append(_spec_to_image(mag))
    w, h = panels[0].size
    canvas = Image.new("L", (2 * w, 2 * h))
    for i, p in enumerate(panels):
        canvas.paste(p, ((i % 2) * w, (i // 2) * h))
    out = _resolve(root, cfg.get("output_dir", "outputs")) / cfg.get("fft_vis_output", "visualize_channels.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


if __name__ == "__main__":
    print(run_visualize_channels())
