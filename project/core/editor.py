import torch
from torch import nn


class SelectiveFrequenceEditor(nn.Module):
    def __init__(
        self,
        strength=1.0,
        radius_low=10.0,
        radius_mid=30.0,
        transition_width=2.0,
        structure_alpha=0.2,
        style_beta=0.4,
        structure_channels=(0, 1),
        style_channels=(2, 3),
        use_window=True,
        window_type="tukey",
        window_alpha=0.25,
        adaptive_strength=False,
        adaptive_target_hf_ratio=0.22,
        adaptive_min_scale=0.6,
        adaptive_max_scale=1.4,
        adaptive_structure_channels=(0, 1),
    ):
        super().__init__()
        if radius_low <= 0:
            raise ValueError("radius_low must be > 0")
        if radius_mid <= radius_low:
            raise ValueError("radius_mid must be > radius_low")
        if transition_width <= 0:
            raise ValueError("transition_width must be > 0")
        if structure_alpha < 0 or style_beta < 0:
            raise ValueError("structure_alpha/style_beta must be >= 0")
        window_type = str(window_type).lower()
        if window_type not in {"none", "hann", "tukey"}:
            raise ValueError("window_type must be one of: none, hann, tukey")
        if not 0.0 <= float(window_alpha) <= 1.0:
            raise ValueError("window_alpha must be in [0, 1]")
        if adaptive_target_hf_ratio <= 0:
            raise ValueError("adaptive_target_hf_ratio must be > 0")
        if adaptive_min_scale <= 0 or adaptive_max_scale <= 0:
            raise ValueError("adaptive_min_scale/adaptive_max_scale must be > 0")
        if adaptive_max_scale < adaptive_min_scale:
            raise ValueError("adaptive_max_scale must be >= adaptive_min_scale")
        adaptive_structure_channels = tuple(int(c) for c in adaptive_structure_channels)
        if any(c < 0 for c in adaptive_structure_channels):
            raise ValueError("adaptive_structure_channels must be non-negative")
        if adaptive_strength and not adaptive_structure_channels:
            raise ValueError("adaptive_structure_channels cannot be empty when adaptive_strength=True")
        self.strength = strength
        self.radius_low = radius_low
        self.radius_mid = radius_mid
        self.transition_width = transition_width
        self.structure_alpha = structure_alpha
        self.style_beta = style_beta
        self.structure_channels = tuple(structure_channels)
        self.style_channels = tuple(style_channels)
        self.use_window = bool(use_window)
        self.window_type = window_type
        self.window_alpha = float(window_alpha)
        self.adaptive_strength = bool(adaptive_strength)
        self.adaptive_target_hf_ratio = float(adaptive_target_hf_ratio)
        self.adaptive_min_scale = float(adaptive_min_scale)
        self.adaptive_max_scale = float(adaptive_max_scale)
        self.adaptive_structure_channels = adaptive_structure_channels

    def _radius_grid(self, h, w, device):
        y, x = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        return torch.sqrt((y - h // 2).float() ** 2 + (x - w // 2).float() ** 2)

    def _gaussian_lowpass(self, r, sigma):
        sigma = max(float(sigma), 1e-6)
        return torch.exp(-(r**2) / (2.0 * sigma**2))

    def _gaussian_bandpass(self, r, sigma_low, sigma_high):
        if sigma_high <= sigma_low:
            raise ValueError("sigma_high must be > sigma_low")
        lowpass_wide = self._gaussian_lowpass(r, sigma_high)
        lowpass_narrow = self._gaussian_lowpass(r, sigma_low)
        return (lowpass_wide - lowpass_narrow).clamp_min(0.0)

    def _tukey_window_1d(self, length, device):
        if length <= 1:
            return torch.ones(length, device=device, dtype=torch.float32)
        if self.window_alpha <= 0.0:
            return torch.ones(length, device=device, dtype=torch.float32)
        if self.window_alpha >= 1.0:
            return torch.hann_window(length, periodic=False, device=device)
        n = torch.arange(length, device=device, dtype=torch.float32)
        x = n / (length - 1)
        w = torch.ones(length, device=device, dtype=torch.float32)
        edge = self.window_alpha / 2.0
        left = x < edge
        right = x > (1.0 - edge)
        w[left] = 0.5 * (
            1.0 + torch.cos(torch.pi * ((2.0 * x[left] / self.window_alpha) - 1.0))
        )
        w[right] = 0.5 * (
            1.0 + torch.cos(torch.pi * ((2.0 * x[right] / self.window_alpha) - (2.0 / self.window_alpha) + 1.0))
        )
        return w

    def _spatial_window(self, h, w, device):
        if not self.use_window or self.window_type == "none":
            return torch.ones((h, w), device=device, dtype=torch.float32)
        if self.window_type == "hann":
            win_h = torch.hann_window(h, periodic=False, device=device)
            win_w = torch.hann_window(w, periodic=False, device=device)
        else:
            win_h = self._tukey_window_1d(h, device)
            win_w = self._tukey_window_1d(w, device)
        return win_h.unsqueeze(1) * win_w.unsqueeze(0)

    def fft_filter(self, channel, mode="lowpass", radius_low=None, radius_mid=None):
        radius_low = self.radius_low if radius_low is None else radius_low
        radius_mid = self.radius_mid if radius_mid is None else radius_mid
        original_dtype = channel.dtype
        channel = channel.float()
        _, h, w = channel.shape
        window_2d = self._spatial_window(h, w, channel.device)
        channel = channel * window_2d.unsqueeze(0)
        f = torch.fft.fft2(channel, dim=(-2, -1))
        fshift = torch.fft.fftshift(f, dim=(-2, -1))
        r = self._radius_grid(h, w, channel.device)
        sigma_low = radius_low * self.transition_width
        sigma_high = radius_mid * self.transition_width
        if mode == "lowpass":
            mask = self._gaussian_lowpass(r, sigma_low)
        elif mode == "bandpass":
            mask = self._gaussian_bandpass(r, sigma_low, sigma_high)
        else:
            raise ValueError(f"unsupported mode: {mode}")
        fshift = fshift * mask.unsqueeze(0).to(fshift.dtype)
        edited = torch.fft.ifft2(torch.fft.ifftshift(fshift, dim=(-2, -1)), dim=(-2, -1)).real
        return edited.to(original_dtype)

    def _estimate_highfreq_ratio(self, z):
        r = self._radius_grid(z.shape[-2], z.shape[-1], z.device)
        high_mask = (r >= float(self.radius_mid)).to(torch.float32)
        ratios = []
        for c in self.adaptive_structure_channels:
            if c >= z.shape[1]:
                raise ValueError(f"adaptive structure channel {c} out of range for C={z.shape[1]}")
            f = torch.fft.fft2(z[:, c].float(), dim=(-2, -1))
            mag = torch.abs(torch.fft.fftshift(f, dim=(-2, -1)))
            high = (mag * high_mask.unsqueeze(0)).sum(dim=(-2, -1))
            total = mag.sum(dim=(-2, -1))
            ratios.append(high / (total + 1e-8))
        return torch.stack(ratios, dim=0).mean()

    def _effective_strength(self, z):
        base = float(self.strength)
        if not self.adaptive_strength:
            return base
        hf_ratio = self._estimate_highfreq_ratio(z)
        target = torch.tensor(self.adaptive_target_hf_ratio, device=z.device, dtype=torch.float32)
        scale = torch.clamp(
            target / (hf_ratio + 1e-8),
            min=self.adaptive_min_scale,
            max=self.adaptive_max_scale,
        )
        return base * float(scale.item())

    def forward(self, z):
        if z.ndim != 4:
            raise ValueError(f"expected latent [B,C,H,W], got shape {tuple(z.shape)}")
        if z.shape[1:] != (4, 64, 64):
            raise ValueError(f"expected latent shape [B,4,64,64], got {tuple(z.shape)}")
        out = z.clone()
        effective_strength = self._effective_strength(z)
        alpha = float(self.structure_alpha) * effective_strength
        beta = float(self.style_beta) * effective_strength
        for c in self.structure_channels:
            if c >= out.shape[1]:
                raise ValueError(f"structure channel {c} out of range for C={out.shape[1]}")
            low = self.fft_filter(out[:, c], mode="lowpass")
            out[:, c] = (1.0 - alpha) * out[:, c] + alpha * low
        for c in self.style_channels:
            if c >= out.shape[1]:
                raise ValueError(f"style channel {c} out of range for C={out.shape[1]}")
            band = self.fft_filter(out[:, c], mode="bandpass")
            out[:, c] = out[:, c] + beta * band
        return out


__all__ = ["SelectiveFrequenceEditor"]
