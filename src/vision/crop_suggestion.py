"""Optional color-based initial crop for red traffic signs.

This is a visual suggestion for the user to inspect, not a sign detector or a
classification decision. Photos without a suitable red region return None.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def suggest_red_sign_crop(image: Image.Image) -> tuple[int, int, int, int] | None:
    """Return an (x1, y1, x2, y2) crop around a prominent red region."""
    preview = image.convert("RGB")
    preview.thumbnail((640, 640))
    width, height = preview.size
    hsv = np.asarray(preview.convert("HSV"), dtype=np.uint8)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((hue < 15) | (hue > 245)) & (saturation > 95) & (value > 55)
    red = ndimage.binary_opening(red, structure=np.ones((3, 3), dtype=bool))
    red = ndimage.binary_closing(red, structure=np.ones((3, 3), dtype=bool))
    labels, count = ndimage.label(red)
    if count == 0:
        return None

    best_box = None
    best_area = 0
    min_area = max(30, int(width * height * 0.001))
    for index, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        ys, xs = region
        box_width, box_height = xs.stop - xs.start, ys.stop - ys.start
        if box_width < width * 0.06 or box_height < height * 0.06:
            continue
        aspect = box_width / box_height
        if not 0.45 <= aspect <= 1.8:
            continue
        if box_width * box_height > width * height * 0.65:
            continue
        area = int(np.count_nonzero(labels[region] == index))
        if area < min_area or area <= best_area:
            continue
        best_box = (xs.start, ys.start, xs.stop, ys.stop)
        best_area = area

    if best_box is None:
        return None
    x1, y1, x2, y2 = best_box
    margin_x = max(4, int((x2 - x1) * 0.12))
    margin_y = max(4, int((y2 - y1) * 0.12))
    scale_x, scale_y = image.width / width, image.height / height
    return (
        max(0, int((x1 - margin_x) * scale_x)),
        max(0, int((y1 - margin_y) * scale_y)),
        min(image.width, int((x2 + margin_x) * scale_x)),
        min(image.height, int((y2 + margin_y) * scale_y)),
    )
