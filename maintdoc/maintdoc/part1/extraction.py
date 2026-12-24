"""Lecture page par page des textes, tableaux et images incorporées."""
from types import SimpleNamespace
from io import BytesIO
import pdfplumber
import pymupdf
from PIL import Image


def extract_pdf(data, filename, visuals=False):
    with pymupdf.open(stream=data, filetype="pdf") as doc, pdfplumber.open(BytesIO(data)) as pdf:
        for n, page in enumerate(doc, 1):
            text = page.get_text().strip()
            if text:
                yield SimpleNamespace(kind="texte", page=n, content=text)
            for table in pdf.pages[n-1].extract_tables():
                content = "\n".join(" | ".join(cell or "" for cell in row) for row in table)
                if content.strip(" |\n"):
                    yield SimpleNamespace(kind="tableau", page=n, content=content)
            if visuals:
                for info in page.get_images(full=True):
                    raw = doc.extract_image(info[0])
                    if raw:
                        image = Image.open(BytesIO(raw["image"])).convert("RGB")
                        image.thumbnail((1024, 1024))
                        yield SimpleNamespace(kind="image", page=n, image=image)
