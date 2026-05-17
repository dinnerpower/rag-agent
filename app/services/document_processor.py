from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)


def extract_images_from_pdf(pdf_path: Path) -> list[bytes]:
    images: list[bytes] = []
    try:
        import fitz
    except ImportError:
        logger.warning("PyMuPDF not installed, skipping image extraction from PDF")
        return images
    try:
        doc = fitz.open(str(pdf_path))
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            for img_index, img in enumerate(page.get_images(full=True)):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                images.append(image_bytes)
    except Exception as exc:
        logger.warning("Failed to extract images from PDF: %s", exc)
    return images


def extract_images_from_docx(docx_path: Path) -> list[bytes]:
    images: list[bytes] = []
    try:
        from docx import Document
    except ImportError:
        return images
    try:
        doc = Document(str(docx_path))
        for rel in doc.part.rels.values():
            if "image" in rel.reltype:
                images.append(rel.target_part.blob)
    except Exception as exc:
        logger.warning("Failed to extract images from DOCX: %s", exc)
    return images


def extract_images_from_pptx(pptx_path: Path) -> list[bytes]:
    images: list[bytes] = []
    try:
        from pptx import Presentation
    except ImportError:
        return images
    try:
        prs = Presentation(str(pptx_path))
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.shape_type == 13:
                    image = shape.image
                    images.append(image.blob)
    except Exception as exc:
        logger.warning("Failed to extract images from PPTX: %s", exc)
    return images


class OcrEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            try:
                import easyocr
                self._reader = easyocr.Reader(
                    ["ch_sim", "en"],
                    gpu=False,
                )
            except ImportError:
                logger.warning("easyocr not installed, OCR disabled")
                self._reader = False
        return self._reader

    def extract_text(self, image_bytes: bytes) -> str:
        reader = self._get_reader()
        if not reader:
            return ""
        try:
            import numpy as np
            from PIL import Image
            pil_image = Image.open(io.BytesIO(image_bytes))
            result = reader.readtext(np.array(pil_image))
            texts = [item[1] for item in result]
            return "\n".join(texts)
        except Exception as exc:
            logger.warning("OCR failed on image: %s", exc)
            return ""


class VlmEngine:
    def __init__(self, settings: Settings):
        self.settings = settings

    def describe(self, image_bytes: bytes, prompt: str = "请详细描述这张图片中的文字和视觉内容。") -> str:
        try:
            import base64
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=self.settings.vlm_model,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url,
                temperature=0,
            )
            b64 = base64.b64encode(image_bytes).decode("utf-8")
            import mimetypes
            mime = mimetypes.guess_type("image.png")[0] or "image/png"
            data_url = f"data:{mime};base64,{b64}"
            msg = llm.invoke([
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]}
            ])
            return msg.content or ""
        except Exception as exc:
            logger.warning("VLM description failed: %s", exc)
            return ""


class DocumentProcessor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.ocr = OcrEngine(settings) if settings.ocr_enabled else None
        self.vlm = VlmEngine(settings) if settings.vlm_enabled else None

    def process_images(self, path: Path) -> list[dict[str, Any]]:
        ext = path.suffix.lower()
        images: list[bytes] = []
        if ext == ".pdf":
            images = extract_images_from_pdf(path)
        elif ext == ".docx":
            images = extract_images_from_docx(path)
        elif ext == ".pptx":
            images = extract_images_from_pptx(path)
        results: list[dict[str, Any]] = []
        for img_bytes in images:
            entry: dict[str, Any] = {"image_bytes": img_bytes}
            if self.ocr:
                entry["ocr_text"] = self.ocr.extract_text(img_bytes)
            if self.vlm:
                entry["vlm_description"] = self.vlm.describe(img_bytes)
            results.append(entry)
        return results

    def enhance_document_text(self, path: Path, original_text: str) -> str:
        extras: list[str] = []
        for item in self.process_images(path):
            parts = []
            if item.get("ocr_text"):
                parts.append(f"[图片OCR文字]: {item['ocr_text']}")
            if item.get("vlm_description"):
                parts.append(f"[图片语义描述]: {item['vlm_description']}")
            if parts:
                extras.extend(parts)
        if extras:
            return original_text + "\n\n" + "\n\n".join(extras)
        return original_text
