"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = box
    return [round(x1 * img_w / 1000), round(y1 * img_h / 1000),
            round(x2 * img_w / 1000), round(y2 * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width = max(3, round(min(image.size) / 150))
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"),
                              (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        pixels = norm1000_to_pixels(box, *image.size)
        draw.rectangle(pixels, outline=color, width=width)
        bounds = draw.textbbox((0, 0), label, font=font)
        label_width, label_height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        x = max(0, min(pixels[0], image.width - label_width - 4))
        y = max(0, pixels[1] - label_height - 6)
        draw.rectangle((x, y, x + label_width + 4, y + label_height + 4), fill=color)
        draw.text((x + 2 - bounds[0], y + 2 - bounds[1]), label, fill="white", font=font)
    if caption:
        bounds = draw.textbbox((0, 0), caption, font=font)
        draw.rectangle((0, 0, bounds[2] - bounds[0] + 8,
                        bounds[3] - bounds[1] + 8), fill="black")
        draw.text((4 - bounds[0], 4 - bounds[1]), caption, fill="white", font=font)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path
