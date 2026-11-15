"""Pictures for an agent to check labels with: an image with its annotations drawn in, a
contact sheet of many, and a grid of numbered crops of one class. Small by design —
an agent that opens every image at full size burns its budget in a few hundred images."""
from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..db import Annotation, ImageAsset
from . import jobs, storage

MAX_SIDE = 1024
MAX_SHEET_IMAGES = 36
MAX_CROPS = 64


class PreviewError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:               # older Pillow: one fixed size
        return ImageFont.load_default()


def _open(pid: int, im: ImageAsset) -> Image.Image:
    path = storage.image_path(pid, im.filename)
    if not path.exists():
        raise PreviewError("IMAGE_FILE_MISSING", f"The file of image {im.id} is missing.")
    return Image.open(path).convert("RGB")


def _jpeg(img: Image.Image, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _label(d: ImageDraw.ImageDraw, xy, text: str, color, font):
    x, y = xy
    box = d.textbbox((x, y), text, font=font)
    d.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=color)
    d.text((x, y), text, fill="black", font=font)


def _draw(img: Image.Image, anns: list[Annotation], classes: dict, scale: float, off=(0.0, 0.0),
          numbers: bool = True, width: int = 2):
    d = ImageDraw.Draw(img)
    font = _font(max(11, img.width // 70))
    for n, a in enumerate(anns, 1):
        cls = classes.get(a.class_id)
        color = cls.color if cls else "#999999"
        data = a.data_obj
        if a.kind == "polygon" and data.get("points"):
            pts = [((x - off[0]) * scale, (y - off[1]) * scale) for x, y in data["points"]]
            d.line(pts + pts[:1], fill=color, width=width)
        b = jobs.box_of(a.kind, data)
        if b is None:
            continue
        x0, y0 = (b["x"] - off[0]) * scale, (b["y"] - off[1]) * scale
        if a.kind == "bbox":
            d.rectangle((x0, y0, x0 + b["w"] * scale, y0 + b["h"] * scale), outline=color, width=width)
        if numbers:
            tag = f"{n} {cls.name if cls else '?'}" + (f" {a.confidence:.2f}" if a.source != "manual" else "")
            _label(d, (max(0, x0), max(0, y0 - font.size - 2) if hasattr(font, "size") else max(0, y0 - 12)),
                   tag, color, font)


def render_image(pid: int, im: ImageAsset, classes: dict, *, region: dict | None = None,
                 max_side: int = MAX_SIDE, overlays: bool = True) -> tuple[bytes, list[dict]]:
    """→ (JPEG, legend). The legend maps the numbers drawn on the picture to annotation uids."""
    img = _open(pid, im)
    off = (0.0, 0.0)
    if region:
        x, y = max(0, int(region["x"])), max(0, int(region["y"]))
        w, h = int(region["w"]), int(region["h"])
        if w < 2 or h < 2:
            raise PreviewError("BAD_REGION", "region needs w and h of at least 2 px.")
        img = img.crop((x, y, min(img.width, x + w), min(img.height, y + h)))
        off = (float(x), float(y))
    max_side = max(64, min(int(max_side), MAX_SIDE))
    scale = min(1.0, max_side / max(img.size))
    if region and max(img.size) < max_side:            # zooming in: enlarge small regions
        scale = min(4.0, max_side / max(img.size))
    if scale != 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    anns = sorted(im.annotations, key=lambda a: a.id)
    if overlays:
        _draw(img, anns, classes, scale, off)
    legend = [{"n": n, "uid": a.uid, "class": classes[a.class_id].name if a.class_id in classes else "?",
               "source": a.source, "confidence": round(a.confidence, 3)} for n, a in enumerate(anns, 1)]
    return _jpeg(img), legend


def contact_sheet(pid: int, images: list[ImageAsset], classes: dict, *, tile: int = 256,
                  cols: int = 0) -> tuple[bytes, list[dict]]:
    """Up to MAX_SHEET_IMAGES images with their annotations, one picture. Each tile shows its image id."""
    images = images[:MAX_SHEET_IMAGES]
    if not images:
        raise PreviewError("NO_IMAGES", "No images to show.")
    cols = cols or min(6, max(1, round(len(images) ** 0.5 + 0.49)))
    tile = max(96, min(int(tile), MAX_SIDE // min(cols, 4)))
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), "#202020")
    d, font = ImageDraw.Draw(sheet), _font(13)
    index = []
    for i, im in enumerate(images):
        try:
            src = _open(pid, im)
        except PreviewError:
            continue
        scale = min(tile / src.width, tile / src.height)
        small = src.resize((max(1, round(src.width * scale)), max(1, round(src.height * scale))), Image.BILINEAR)
        _draw(small, list(im.annotations), classes, scale, numbers=False, width=1)
        ox, oy = (i % cols) * tile, (i // cols) * tile
        sheet.paste(small, (ox + (tile - small.width) // 2, oy + (tile - small.height) // 2))
        _label(d, (ox + 3, oy + 2), f"#{im.id}", "#FFC53D", font)
        index.append({"image_id": im.id, "tile": i + 1, "annotations": len(im.annotations), "status": im.status})
    return _jpeg(sheet, 75), index


def class_crops(pid: int, items: list[tuple[ImageAsset, Annotation]], classes: dict, *, tile: int = 128,
                cols: int = 8, context: float = 0.25) -> tuple[bytes, list[dict]]:
    """A grid of numbered crops, one object each (with a little context around it and its
    outline drawn in). → (JPEG, [{tile, image_id, uid, confidence}]) — the workhorse of
    visual review: dozens of objects in one look, answered by tile number."""
    items = items[:MAX_CROPS]
    if not items:
        raise PreviewError("NO_OBJECTS", "No objects of that class match.")
    cols = max(1, min(int(cols), 8))
    tile = max(64, min(int(tile), 160))
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), "#202020")
    d, font = ImageDraw.Draw(sheet), _font(13)
    opened: dict[int, Image.Image] = {}
    index = []
    for i, (im, a) in enumerate(items):
        b = jobs.box_of(a.kind, a.data_obj)
        if b is None:
            continue
        try:
            src = opened.get(im.id) or _open(pid, im)
        except PreviewError:
            continue
        opened = {im.id: src}                       # keep only the last image open
        pad = max(4.0, context * max(b["w"], b["h"]))
        x0, y0 = max(0, int(b["x"] - pad)), max(0, int(b["y"] - pad))
        x1, y1 = min(src.width, int(b["x"] + b["w"] + pad) + 1), min(src.height, int(b["y"] + b["h"] + pad) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        crop = src.crop((x0, y0, x1, y1))
        scale = min(tile / crop.width, tile / crop.height)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.BILINEAR)
        _draw(crop, [a], classes, scale, (float(x0), float(y0)), numbers=False, width=1)
        ox, oy = (i % cols) * tile, (i // cols) * tile
        sheet.paste(ImageOps.pad(crop, (tile, tile), color="#202020"), (ox, oy))
        _label(d, (ox + 2, oy + 1), str(i + 1), "#FFC53D", font)
        index.append({"tile": i + 1, "image_id": im.id, "uid": a.uid, "source": a.source,
                      "confidence": round(a.confidence, 3)})
    return _jpeg(sheet, 80), index
