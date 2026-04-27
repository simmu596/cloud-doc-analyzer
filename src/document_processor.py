"""Document extraction and processing engine."""
import io
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image

from .utils import logger

# Optional OCR
try:
    import pytesseract
    # Configure tesseract path for different environments
    if os.path.exists('/usr/bin/tesseract'):
        pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'
    elif os.path.exists('/usr/local/bin/tesseract'):
        pytesseract.pytesseract.tesseract_cmd = '/usr/local/bin/tesseract'
    elif os.name == 'nt':
        # Windows - try common locations
        windows_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        ]
        for path in windows_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("pytesseract not available. OCR disabled.")

# Optional PDF
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("PyPDF2 not available. PDF processing disabled.")

# Optional DOCX
try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    logger.warning("python-docx not available. DOCX processing disabled.")


class DocumentProcessor:
    """Extract text and metadata from various document formats."""
    
    SUPPORTED_TYPES = {
        "text/plain": "txt",
        "application/pdf": "pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/jpg": "jpg",
    }
    
    def __init__(self, enable_ocr: bool = True):
        self.enable_ocr = enable_ocr and OCR_AVAILABLE
        self.results: List[Dict] = []
    
    def process_file(self, uploaded_file) -> Dict:
        """Process a single uploaded file and return extraction results."""
        file_type = uploaded_file.type
        file_name = uploaded_file.name
        file_size = len(uploaded_file.getvalue())
        
        logger.info(f"Processing file: {file_name} ({file_type})")
        
        if file_type not in self.SUPPORTED_TYPES:
            return {
                "success": False,
                "filename": file_name,
                "error": f"Unsupported file type: {file_type}",
                "text": "",
                "metadata": {},
            }
        
        ext = self.SUPPORTED_TYPES[file_type]
        
        try:
            if ext == "txt":
                text, metadata = self._extract_txt(uploaded_file)
            elif ext == "pdf" and PDF_AVAILABLE:
                text, metadata = self._extract_pdf(uploaded_file)
            elif ext == "docx" and DOCX_AVAILABLE:
                text, metadata = self._extract_docx(uploaded_file)
            elif ext in ("png", "jpg"):
                text, metadata = self._extract_image(uploaded_file)
            else:
                return {
                    "success": False,
                    "filename": file_name,
                    "error": f"Processor for {ext} not available",
                    "text": "",
                    "metadata": {},
                }
            
            result = {
                "success": True,
                "filename": file_name,
                "file_type": ext,
                "file_size": file_size,
                "text": text,
                "metadata": metadata,
                "error": None,
            }
            self.results.append(result)
            return result
            
        except Exception as e:
            logger.error(f"Error processing {file_name}: {e}")
            return {
                "success": False,
                "filename": file_name,
                "error": str(e),
                "text": "",
                "metadata": {},
            }
    
    def _extract_txt(self, uploaded_file) -> Tuple[str, Dict]:
        """Extract text from plain text file."""
        text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        metadata = {
            "lines": text.count("\n") + 1,
            "words": len(text.split()),
            "characters": len(text),
        }
        return text, metadata
    
    def _extract_pdf(self, uploaded_file) -> Tuple[str, Dict]:
        """Extract text from PDF."""
        reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.getvalue()))
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        
        text = "\n".join(text_parts)
        metadata = {
            "pages": len(reader.pages),
            "words": len(text.split()),
            "characters": len(text),
        }
        return text, metadata
    
    def _extract_docx(self, uploaded_file) -> Tuple[str, Dict]:
        """Extract text from Word document."""
        doc = docx.Document(io.BytesIO(uploaded_file.getvalue()))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs)
        
        metadata = {
            "paragraphs": len(paragraphs),
            "words": len(text.split()),
            "characters": len(text),
        }
        return text, metadata
    
    def _extract_image(self, uploaded_file) -> Tuple[str, Dict]:
        """Extract text from image using OCR."""
        image = Image.open(io.BytesIO(uploaded_file.getvalue()))
        metadata = {
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
        }
        
        if self.enable_ocr:
            try:
                text = pytesseract.image_to_string(image)
                metadata["ocr_enabled"] = True
                metadata["words"] = len(text.split())
            except Exception as e:
                text = f"[OCR Error: {str(e)}]"
                metadata["ocr_enabled"] = False
                metadata["ocr_error"] = str(e)
                metadata["note"] = "OCR failed. Tesseract may not be installed."
        else:
            text = ""
            metadata["ocr_enabled"] = False
            metadata["note"] = "OCR not available. Install pytesseract and Tesseract-OCR engine."
        
        return text, metadata
    
    def get_combined_text(self) -> str:
        """Get all extracted text combined."""
        return "\n\n".join(r["text"] for r in self.results if r["success"])
    
    def get_stats(self) -> Dict:
        """Get processing statistics."""
        total = len(self.results)
        successful = sum(1 for r in self.results if r["success"])
        return {
            "total_files": total,
            "successful": successful,
            "failed": total - successful,
            "total_words": sum(r["metadata"].get("words", 0) for r in self.results if r["success"]),
            "total_characters": sum(r["metadata"].get("characters", 0) for r in self.results if r["success"]),
        }

