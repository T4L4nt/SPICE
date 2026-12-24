# SPICE: Selective Preservation with Independent Channel Enhancement

Training-free, channel-selective frequency editing in the Stable Diffusion 1.5 VAE latent space.

![SPICE Overview](figures/structure.svg)

## Method

Given an image encoded by the SD1.5 VAE into $z \in \mathbb{R}^{B \times 4 \times 64 \times 64}$:

- **Structure preservation (`c0`, `c1`)** — read-only channels used solely to estimate structural complexity via their high-frequency spectral ratio ($r \ge r_{\text{mid}}$). They are never modified.
- **Selective style enhancement (`c2`, `c3`)** — edited via a 2D FFT Difference-of-Gaussians (DoG) spectral shaping filter (with optional Tukey/Hann windowing) and injected back as $z_c \leftarrow z_c + (\beta \cdot s_{\text{eff}})\,\mathcal{F}^{-1}(H \cdot \mathcal{F}(z_c))$.
- **Adaptive strength** — scales editor strength inversely with the structural high-frequency ratio:
  ```text
  scale              = clamp(target_hf_ratio / hf_ratio, min_scale, max_scale)
  effective_strength = editor_strength * scale
  ```

![Frequency Pipeline](figures/fig3_frequency_pipeline.png)

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare model weights

Place Stable Diffusion 1.5 (`v1-5-pruned-emaonly.safetensors`) and its config (`v1-inference.yaml`) in `models/`, or update `model_path` / `original_config` in `configs/config.yaml`.

### 3. Run inference

**Single image:**
```bash
python -m project.pipelines.img2img
```

**Batch directory:**
```bash
python scripts/spice.py --config configs/config.yaml --input-dir path/to/images --output-dir outputs/spice
```

### 4. Run unit tests

```bash
python -m unittest discover -s project/tests
```

## Results

![Qualitative Comparison](figures/fig6_qualitative_comparison.png)

## Repository Structure

```text
.
├── configs/
│   └── config.yaml              # Default configuration
├── figures/                     # Overview and qualitative figures
├── project/
│   ├── core/editor.py           # SelectiveFrequenceEditor (core module)
│   ├── pipelines/img2img.py     # Single-image SD1.5 Img2Img pipeline
│   ├── utils/                   # Pipeline hook and image utilities
│   └── tests/                   # Unit tests
└── scripts/
    └── spice.py                 # Batch inference entrypoint
```

## License

This project is released under the [MIT License](LICENSE).
