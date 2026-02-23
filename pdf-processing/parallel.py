import io
import json
import os
import sys
import time

import numpy as np
import pymupdf
from PIL import Image
from multiprocessing import Pool
from multiprocessing.shared_memory import SharedMemory
from transformers import pipeline

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(_SCRIPT_DIR, "DnD_BasicRules_2018.pdf")
IMAGE_DIR = os.path.join(_SCRIPT_DIR, "static")
CLASSIFIER_MODEL = "openai/clip-vit-base-patch32"
IMG_H = 224
IMG_W = 224
IMG_C = 3
BATCH_SIZE = 32

IMAGE_LABELS = [
    "map or dungeon layout",
    "monster or creature illustration",
    "character or hero portrait",
    "spell or magical effect",
    "weapon or equipment",
    "table or chart",
    "landscape or environment",
    "decorative border or symbol",
]

META_DTYPE = np.dtype([
    ("page_num", np.int32),
    ("img_idx", np.int32),
    ("x0", np.float32),
    ("y0", np.float32),
    ("x1", np.float32),
    ("y1", np.float32),
    ("orig_w", np.int32),
    ("orig_h", np.int32),
    ("valid", np.uint8),
])


class CaptionedImage:
    def __init__(self, page_num: int, index: int, bbox: tuple, image: Image.Image,
                 orig_w: int, orig_h: int, image_type: str = "", score: float = 0.0, image_file: str = ""):
        self.page_num = page_num
        self.index = index
        self.bbox = bbox
        self.image = image        # 224x224 resized (from shared memory)
        self.orig_w = orig_w      # original dimensions before resize
        self.orig_h = orig_h
        self.image_type = image_type
        self.score = score
        self.image_file = image_file

    def to_dict(self) -> dict:
        x0, y0, x1, y1 = self.bbox
        return {
            "page_num": self.page_num,
            "index": self.index,
            "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            "width": self.orig_w,
            "height": self.orig_h,
            "image_type": self.image_type,
            "score": round(self.score, 4),
            "file": self.image_file,
        }


class PageContent:
    def __init__(self, page_num: int, text: str, images: list[CaptionedImage]):
        self.page_num = page_num
        self.text = text
        self.images = images

    def to_dict(self) -> dict:
        return {
            "page_num": self.page_num,
            "text": self.text,
            "images": [img.to_dict() for img in self.images],
        }


class Document:
    def __init__(self, pages: list[PageContent]):
        self.pages = pages

    def to_dict(self) -> dict:
        return {
            "path": PDF_PATH,
            "pages": [page.to_dict() for page in self.pages],
        }


def scan_pdf(path: str) -> tuple[int, int]:
    doc = pymupdf.open(path)
    num_pages = len(doc)
    max_per_page = max(
        (len(page.get_images(full=True)) for page in doc), default=0
    )
    doc.close()
    return num_pages, max(max_per_page, 1)


_classifier = None


def init_classifier():
    """Pool initializer: load CLIP once per worker process."""
    global _classifier
    print(f"Loading classifier ({CLASSIFIER_MODEL}) …")
    _classifier = pipeline("zero-shot-image-classification", model=CLASSIFIER_MODEL)


def classify_chunk(args):
    """Worker: attach to shared pixel memory, classify an assigned slice of images."""
    coords, px_name, pixel_shape = args
    shm_px = SharedMemory(name=px_name)
    pixels = np.ndarray(pixel_shape, dtype=np.uint8, buffer=shm_px.buf)
    pils = [Image.fromarray(pixels[pi, sl]) for pi, sl in coords]
    results = _classifier(pils, candidate_labels=IMAGE_LABELS, batch_size=BATCH_SIZE) if pils else []
    shm_px.close()
    return [(pi, sl, r[0]["label"], r[0]["score"]) for (pi, sl), r in zip(coords, results)]


def process_image(img_index, img_info, bbox_map, page_bbox, page_num, page_idx, doc, pixels, meta, slot):
    xref = img_info[0]
    try:
        raw = doc.extract_image(xref)["image"]
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        print(f"Could not process image {img_index} on page {page_num}")
        return False

    bbox = bbox_map.get(xref, page_bbox)

    image_file = os.path.join(IMAGE_DIR, f"{page_num}_{img_index}.png")
    pil.save(image_file)

    pixels[page_idx, slot] = np.asarray(pil.resize((IMG_W, IMG_H)), dtype=np.uint8)
    meta[page_idx, slot] = (page_num, img_index, bbox[0], bbox[1], bbox[2], bbox[3], pil.width, pil.height, 1)
    return True


def process_page(args):
    """Worker: attach to shared memory, process all images on one page."""
    page_idx, pdf_path, px_name, mt_name, pixel_shape = args

    shm_px = SharedMemory(name=px_name)
    shm_mt = SharedMemory(name=mt_name)
    pixels = np.ndarray(pixel_shape, dtype=np.uint8, buffer=shm_px.buf)
    meta = np.ndarray(pixel_shape[:2], dtype=META_DTYPE, buffer=shm_mt.buf)

    page_num = page_idx + 1
    doc = pymupdf.open(pdf_path)
    page = doc[page_idx]

    bbox_map: dict[int, tuple] = {}
    for info in page.get_image_info(xrefs=True):
        if "bbox" in info and "xref" in info:
            bbox_map[info["xref"]] = tuple(float(v) for v in info["bbox"])

    page_bbox = (0.0, 0.0, float(page.rect.width), float(page.rect.height))

    slot = 0
    for img_index, img_info in enumerate(page.get_images(full=True)):
        if slot >= pixel_shape[1]:
            break
        if process_image(img_index, img_info, bbox_map, page_bbox, page_num, page_idx, doc, pixels, meta, slot):
            slot += 1

    doc.close()
    shm_px.close()  # detach — do NOT unlink, main process owns the blocks
    shm_mt.close()
    return page_idx, slot


def process_pdf(pdf_path, px_name, mt_name, pixel_shape, n_workers):
    """Dispatch one worker per page and return extraction results."""
    worker_args = [
        (p, pdf_path, px_name, mt_name, pixel_shape)
        for p in range(pixel_shape[0])
    ]
    with Pool(processes=min(pixel_shape[0], n_workers)) as pool:
        results = pool.map(process_page, worker_args)
    return results


def save_json(doc: Document, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"Wrote document to {out_path}")


def main():
    start = time.time()

    n_workers = int(sys.argv[1])

    print(f"Workers: {n_workers}")
    print(f"Processing {PDF_PATH} …\n")
    num_pages, max_per_page = scan_pdf(PDF_PATH)
    pixel_shape = (num_pages, max_per_page, IMG_H, IMG_W, IMG_C)
    meta_shape = (num_pages, max_per_page)
    pixel_bytes = int(np.prod(pixel_shape))
    meta_bytes = int(np.prod(meta_shape)) * META_DTYPE.itemsize

    shm_px = SharedMemory(create=True, size=pixel_bytes)
    shm_mt = SharedMemory(create=True, size=meta_bytes)
    try:
        np.ndarray(pixel_shape, dtype=np.uint8, buffer=shm_px.buf)[:] = 0
        np.ndarray(meta_shape, dtype=META_DTYPE, buffer=shm_mt.buf)[:] = 0

        results = process_pdf(PDF_PATH, shm_px.name, shm_mt.name, pixel_shape, n_workers)

        pixels = np.ndarray(pixel_shape, dtype=np.uint8, buffer=shm_px.buf)
        meta = np.ndarray(meta_shape, dtype=META_DTYPE, buffer=shm_mt.buf)

        flat_coords = []
        for page_idx, n_slots in sorted(results):
            for slot in range(n_slots):
                if meta[page_idx, slot]["valid"]:
                    flat_coords.append((page_idx, slot))

        print(f"Loading classifier ({CLASSIFIER_MODEL}) …")
        classifier = pipeline("zero-shot-image-classification", model=CLASSIFIER_MODEL)
        pils = [Image.fromarray(pixels[pi, sl]) for pi, sl in flat_coords]
        raw_results = classifier(pils, candidate_labels=IMAGE_LABELS, batch_size=BATCH_SIZE) if pils else []
        clf_results = {(pi, sl): (r[0]["label"], r[0]["score"]) for (pi, sl), r in zip(flat_coords, raw_results)}

        pdf = pymupdf.open(PDF_PATH)
        page_contents = {
            i: PageContent(page_num=i + 1, text=pdf[i].get_text().strip(), images=[])
            for i in range(num_pages)
        }
        pdf.close()

        for (page_idx, slot), (image_type, score) in clf_results.items():
            m = meta[page_idx, slot]
            bbox = (float(m["x0"]), float(m["y0"]), float(m["x1"]), float(m["y1"]))
            img_file = os.path.join(IMAGE_DIR, f"{int(m['page_num'])}_{int(m['img_idx'])}.png")
            page_contents[page_idx].images.append(
                CaptionedImage(
                    page_num=int(m["page_num"]),
                    index=int(m["img_idx"]),
                    bbox=bbox,
                    image=Image.fromarray(pixels[page_idx, slot]),
                    orig_w=int(m["orig_w"]),
                    orig_h=int(m["orig_h"]),
                    image_type=image_type,
                    score=score,
                    image_file=img_file,
                )
            )

        for pc in page_contents.values():
            pc.images.sort(key=lambda img: img.index)

        document = Document(pages=[page_contents[i] for i in range(num_pages)])
        print(f"Processing took {time.time() - start} seconds")

        out_path = os.path.splitext(PDF_PATH)[0] + ".json"
        save_json(document, out_path)
    finally:
        shm_px.close()
        shm_px.unlink()
        shm_mt.close()
        shm_mt.unlink()


if __name__ == "__main__":
    main()
