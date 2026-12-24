import torch


def hijack_img2img_pipeline(pipe, editor):
    original_get = getattr(pipe, "_spice_prepare_latents_original", None)
    if original_get is None:
        original_get = pipe.prepare_latents
        pipe._spice_prepare_latents_original = original_get
    pipe._spice_editor = editor

    def prepare_latents(*args, **kwargs):
        latents = original_get(*args, **kwargs)
        edited = pipe._spice_editor(latents)
        return edited.to(device=latents.device, dtype=latents.dtype)

    pipe.prepare_latents = prepare_latents
    return pipe


def run_img2img_with_editor(pipe, prompt, image, editor, strength=0.8, **kwargs):
    pipe = hijack_img2img_pipeline(pipe, editor)
    with torch.no_grad():
        return pipe(prompt=prompt, image=image, strength=strength, **kwargs)
