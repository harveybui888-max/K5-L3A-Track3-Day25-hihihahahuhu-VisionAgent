"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError("raw_box phải có đúng 4 số")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in raw_box):
        raise ValueError("raw_box phải chứa số, không phải bool")

    values = [float(value) for value in raw_box]
    if not all(value == value and abs(value) != float("inf") for value in values):
        raise ValueError("raw_box phải chứa số hữu hạn")

    if INFERRED_ORDER == "yxyx":
        y1, x1, y2, x2 = values
        values = [x1, y1, x2, y2]

    if INFERRED_SCALE == "relative01":
        values = [value * 1000 for value in values]
    elif INFERRED_SCALE == "absolute_pixels":
        if (isinstance(img_w, bool) or isinstance(img_h, bool)
                or not isinstance(img_w, (int, float)) or not isinstance(img_h, (int, float))
                or img_w <= 0 or img_h <= 0):
            raise ValueError("img_w và img_h phải là số dương")
        values = [
            values[0] * 1000 / img_w,
            values[1] * 1000 / img_h,
            values[2] * 1000 / img_w,
            values[3] * 1000 / img_h,
        ]

    x1, y1, x2, y2 = values
    return [
        round(min(1000.0, max(0.0, min(x1, x2))), 1),
        round(min(1000.0, max(0.0, min(y1, y2))), 1),
        round(min(1000.0, max(0.0, max(x1, x2))), 1),
        round(min(1000.0, max(0.0, max(y1, y2))), 1),
    ]
