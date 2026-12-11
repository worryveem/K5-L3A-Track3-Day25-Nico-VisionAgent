"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    sx, sy = img_w / 1000.0, img_h / 1000.0
    px = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    return [max(0, min(img_w, px[0])), max(0, min(img_h, px[1])),
            max(0, min(img_w, px[2])), max(0, min(img_h, px[3]))]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    width = max(3, round(min(w, h) / 150))
    font_size = max(14, round(min(w, h) / 30))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    def _label(box_px, text, color, above: bool):
        """GOLD: nhãn trên góc trái box; PRED: nhãn dưới góc phải box (tránh đè nhau khi 2 box sát nhau)."""
        x1, y1, x2, y2 = box_px
        pad = max(2, width // 2)
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0] + 2 * pad, tb[3] - tb[1] + 2 * pad
        if above:
            x, y = x1, max(0, y1 - th)
        else:
            x, y = max(0, x2 - tw), min(h - th, y2)
        draw.rectangle([x, y, x + tw, y + th], fill=color)
        draw.text((x + pad - tb[0], y + pad - tb[1]), text, fill=(255, 255, 255), font=font)

    for box, color, name, above in ((gold_box, GOLD_COLOR, "GOLD", True), (pred_box, PRED_COLOR, "PRED", False)):
        if not box:
            continue
        px = norm1000_to_pixels(box, w, h)
        draw.rectangle(px, outline=color, width=width)
        _label(px, name, color, above)

    if caption:
        pad = max(4, width)
        tb = draw.textbbox((pad, pad), caption, font=font)
        draw.rectangle([0, 0, tb[2] + pad, tb[3] + pad], fill=(0, 0, 0))
        draw.text((pad, pad), caption, fill=(255, 255, 255), font=font)

    img.save(out_path, format="PNG")
    return out_path
