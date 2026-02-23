import io
import json
import os

import pymupdf
from PIL import Image
import time
from transformers import pipeline

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(_SCRIPT_DIR, "DnD_BasicRules_2018.pdf")
IMAGE_DIR = os.path.join(_SCRIPT_DIR, "static")
CLASSIFIER_MODEL = "openai/clip-vit-base-patch32"

# D&D image categories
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

class CaptionedImage:
    def __init__(self, page_num: int, index: int, bbox: tuple, image: Image.Image, image_type: str = "", score: float = 0.0, image_file: str = ""):
        self.page_num = page_num
        self.index = index
        self.bbox = bbox        # (x0, y0, x1, y1) in pts
        self.image = image
        self.image_type = image_type  # top label from zero-shot classifier
        self.score = score       # classifier confidence
        self.image_file = image_file  # path to saved PNG, e.g. "static/21_0.png"

    def to_dict(self) -> dict:
        x0, y0, x1, y1 = self.bbox
        return {
            "page_num":   self.page_num,
            "index":      self.index,
            "bbox":       {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            "width":      self.image.width,
            "height":     self.image.height,
            "image_type": self.image_type,
            "score":      round(self.score, 4),
            "file":       self.image_file,
        }


class PageContent:
    def __init__(self, page_num: int, text: str, images: list[CaptionedImage]):
        self.page_num = page_num
        self.text = text
        self.images = images

    def to_dict(self) -> dict:
        return {
            "page_num": self.page_num,
            "text":     self.text,
            "images":   [img.to_dict() for img in self.images],
        }


class Document:
    def __init__(self, pages: list[PageContent]):
        self.pages = pages

    def to_dict(self) -> dict:
        return {
            "path":  PDF_PATH,
            "pages": [page.to_dict() for page in self.pages],
        }


def process_image(img_index, img_info, bbox_map, page_bbox, page_num, page, classifier):
    xref = img_info[0]
    try:
        raw = page.parent.extract_image(xref)["image"]  # page.parent is the Document
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        print(f"Could not process image {img_index} on page {page_num}")
        return None
    
    bbox       = bbox_map.get(xref, page_bbox)
    result     = classifier(pil, candidate_labels=IMAGE_LABELS)
    image_type = result[0]["label"]
    score      = result[0]["score"]

    image_file = os.path.join(IMAGE_DIR, f"{page_num}_{img_index}.png")
    pil.save(image_file)

    return CaptionedImage(page_num=page_num, index=img_index, bbox=bbox,
                          image=pil, image_type=image_type, score=score,
                          image_file=image_file)

def process_page(page_num, page, classifier):
    text = page.get_text().strip()

    bbox_map: dict[int, tuple] = {}
    for info in page.get_image_info(xrefs=True):
        if "bbox" in info and "xref" in info:
            bbox_map[info["xref"]] = tuple(float(v) for v in info["bbox"])

    page_bbox = (0.0, 0.0, float(page.rect.width), float(page.rect.height))

    images = []
    for img_index, img_info in enumerate(page.get_images(full=True)):
        img = process_image(img_index, img_info, bbox_map, page_bbox, page_num, page, classifier)
        if img is not None:
            images.append(img)

    return PageContent(page_num, text, images)

def process_pdf(pdf_path: str, classifier) -> Document:
    pdf = pymupdf.open(pdf_path)

    pages = []
    for i, page in enumerate(pdf):
        page_num = i + 1
        new_page = process_page(page_num, page, classifier)
        pages.append(new_page)

    pdf.close()
    return Document(pages)


def save_json(doc: Document, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"Wrote document to {out_path}")

def main():
    start = time.time()
    print(f"Loading classifier ({CLASSIFIER_MODEL}) …")
    classifier = pipeline("zero-shot-image-classification", model=CLASSIFIER_MODEL)

    print(f"Processing {PDF_PATH} …\n")
    start = time.time()
    document = process_pdf(PDF_PATH, classifier)
    print(f"Processing took {time.time() - start} seconds")

    out_path = os.path.splitext(PDF_PATH)[0] + ".json"
    save_json(document, out_path)

if __name__ == "__main__":
    main()