"""Extraction page par page et OCR local pour les scans et figures."""
from io import BytesIO
import os

import pdfplumber
import pymupdf
import pytesseract
from PIL import Image, ImageOps
from llama_index.core.node_parser import SentenceSplitter


def photo(raw):
    with Image.open(BytesIO(raw)) as im:
        if im.width * im.height > 24000000:
            raise ValueError("Image trop grande (24 mégapixels maximum).")
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1280, 1280))
        return im


def png(im):
    output = BytesIO()
    im.save(output, format="PNG")
    return output.getvalue()


def read_image(im):
    try:
        return pytesseract.image_to_string(
            im, lang=os.getenv("MAINTDOC_OCR", "fra+eng"), timeout=15).strip()
    except (OSError, RuntimeError, pytesseract.TesseractError) as exc:
        raise ValueError("OCR indisponible. Vérifiez Tesseract et ses langues fra et eng, "
                         "ou décochez l’OCR pour les PDF natifs.") from exc


def parse(raw, ocr=True):
    splitter = SentenceSplitter(chunk_size=100, chunk_overlap=15, tokenizer=lambda s: s.split())
    with pymupdf.open(stream=raw, filetype="pdf") as doc, pdfplumber.open(BytesIO(raw)) as tables:
        if doc.needs_pass or len(doc) > 300:
            raise ValueError("Utilisez un PDF déverrouillé de 300 pages maximum.")
        for n, page in enumerate(doc, 1):
            text = page.get_text().strip()
            scan = len(text) < 50
            drawings = bool(page.get_drawings())
            if scan or drawings:
                factor = min(2.0, 2200 / max(page.rect.width, page.rect.height))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(factor, factor), alpha=False)
                page_image = pix.tobytes("png")
                if scan and ocr:
                    text = read_image(Image.open(BytesIO(page_image))) or text
                yield dict(page=n, kind="page", label=f"Vue de la page {n}",
                           image=page_image, content=text[:600])
            if text:
                for i, chunk in enumerate(splitter.split_text(text), 1):
                    yield dict(page=n, kind="texte", label=f"Passage {i}", content=chunk)
            for i, table in enumerate(tables.pages[n-1].extract_tables(), 1):
                lines = [" | ".join(str(c or "") for c in row) for row in table]
                for start in range(1, max(2, len(lines)), 6):
                    if lines:
                        yield dict(page=n, kind="tableau", label=f"Tableau {i} · ligne {start}",
                                   content="\n".join(lines[:1] + lines[start:start+6]))
            seen = set()
            for i, info in enumerate(page.get_images(full=True), 1):
                xref = info[0]
                if not xref or xref in seen:
                    continue
                seen.add(xref)
                extracted = doc.extract_image(xref)
                if not extracted:
                    continue
                original = extracted["image"]
                im = photo(original)
                if min(im.size) < 30:
                    continue
                yield dict(page=n, kind="figure", label=f"Image extraite {i}",
                           image=original, content=read_image(im) if ocr else "")
