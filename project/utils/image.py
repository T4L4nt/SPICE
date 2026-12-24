from PIL import Image


def center_crop_resize(image: Image.Image, width: int, height: int) -> Image.Image:
    src_w, src_h = image.size
    target_ratio = width / height
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        crop_h = src_h
        crop_w = int(round(crop_h * target_ratio))
    else:
        crop_w = src_w
        crop_h = int(round(crop_w / target_ratio))
    left = (src_w - crop_w) // 2
    top = (src_h - crop_h) // 2
    cropped = image.crop((left, top, left + crop_w, top + crop_h))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return cropped.resize((width, height), resampling)
