import os
import requests
import zipfile
import io
from pypdf import PdfReader
from typing import List, Dict, Any

class FileTools:
    """Tools for handling file downloads and extraction (PDF, ZIP)."""

    def read_pdf(self, url: str) -> str:
        """
        Download a PDF from a URL and extract its text.
        
        Args:
            url: The URL of the PDF file.
            
        Returns:
            Extracted text from the PDF.
        """
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            with io.BytesIO(response.content) as f:
                reader = PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            return f"Error reading PDF: {e}"

    def read_zip(self, url: str) -> str:
        """
        Download a ZIP file from a URL, extract it, and list/read contents.
        
        Args:
            url: The URL of the ZIP file.
            
        Returns:
            A string summary of the ZIP contents (filenames and preview of text files).
        """
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Save to tmp to inspect structure if needed, but we can process in memory or extract to tmp
            # Let's extract to a temp dir
            import tempfile
            import shutil
            
            data_dir = os.getenv("DATA_DIR", "/tmp")
            extract_dir = tempfile.mkdtemp(dir=data_dir)
            
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                z.extractall(extract_dir)
                
                file_summaries = []
                for root, dirs, files in os.walk(extract_dir):
                    for file in files:
                        file_path = os.path.join(root, file)
                        rel_path = os.path.relpath(file_path, extract_dir)
                        
                        # Try to read text content if it's small and looks like text
                        content_preview = ""
                        try:
                            if os.path.getsize(file_path) < 100000: # < 100KB
                                with open(file_path, 'r', errors='ignore') as f:
                                    content = f.read()
                                    # Check if binary (simple heuristic)
                                    if '\0' not in content:
                                        content_preview = f"\nContent:\n{content[:500]}..." if len(content) > 500 else f"\nContent:\n{content}"
                                    else:
                                        content_preview = " (Binary file)"
                            else:
                                content_preview = " (File too large to preview)"
                        except Exception:
                            content_preview = " (Could not read content)"
                            
                        file_summaries.append(f"File: {rel_path}{content_preview}")
                
            shutil.rmtree(extract_dir)
            return "\n---\n".join(file_summaries)
            
        except Exception as e:
            return f"Error reading ZIP: {e}"
