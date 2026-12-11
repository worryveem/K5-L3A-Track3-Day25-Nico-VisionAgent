"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Hai hằng số dưới đây điền theo KẾT QUẢ đo trong convention_probe.json trên endpoint của nhóm.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"  # mean IoU 0.6467, cao nhất trong 6 giả thuyết
INFERRED_ORDER = "xyxy"      # yxyx chỉ đạt 0.1424


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise NotImplementedError("Chưa điền INFERRED_SCALE / INFERRED_ORDER theo convention_probe.json")
    a, b, c, d = map(float, raw_box)
    x1, y1, x2, y2 = (a, b, c, d) if INFERRED_ORDER == "xyxy" else (b, a, d, c)
    if INFERRED_SCALE == "norm1000":
        sx = sy = 1.0
    elif INFERRED_SCALE == "relative01":
        sx = sy = 1000.0
    else:  # absolute_pixels
        sx, sy = 1000.0 / img_w, 1000.0 / img_h
    x1, x2 = sorted((x1 * sx, x2 * sx))
    y1, y2 = sorted((y1 * sy, y2 * sy))
    clip = lambda v: max(0.0, min(1000.0, v))  # noqa: E731
    return [clip(x1), clip(y1), clip(x2), clip(y2)]
