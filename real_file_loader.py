"""
Real File Loader
Loads actual files from GovDocs1 and Enron Email datasets
Replaces the synthetic dataset generator with real file reading
"""

import os
import sys
import time
import email
from pathlib import Path
from typing import List, Optional
import mimetypes

# PDF support
try:
    import pypdf

    HAS_PDF = True
except ImportError:
    print("WARNING: pypdf not installed. PDF files will be skipped.")
    print("Install: pip install pypdf")
    HAS_PDF = False

# DOCX support
try:
    import docx

    HAS_DOCX = True
except ImportError:
    print("WARNING: python-docx not installed. DOCX files will be skipped.")
    print("Install: pip install python-docx")
    HAS_DOCX = False

from src.utils.data_structures import FileMetadata


class RealFileLoader:
    """
    Loads real files from filesystem

    Supports:
    - GovDocs1 Corpus: PDF, DOC, DOCX, XLS, TXT, HTML
    - Enron Email Dataset: .eml email files
    - General text files
    """

    def __init__(self):
        self.supported_extensions = {
            '.txt', '.text',  # Plain text
            '.pdf',  # PDF documents
            '.doc', '.docx',  # Word documents
            '.eml', '.msg',  # Email files
            '.html', '.htm',  # HTML files
            '.csv', '.tsv',  # Spreadsheets (as text)
            '.log',  # Log files
            '.md', '.markdown',  # Markdown
        }

        self.files_loaded = 0
        self.files_skipped = 0
        self.errors = []

    def load_from_directory(self,
                            directory: str,
                            max_files: Optional[int] = None,
                            recursive: bool = True) -> List[FileMetadata]:
        """
        Load all supported files from a directory

        Args:
            directory: Path to directory containing files
            max_files: Maximum number of files to load (None = all)
            recursive: Search subdirectories recursively

        Returns:
            List of FileMetadata objects
        """
        print(f"\n{'=' * 70}")
        print(f"LOADING REAL FILES FROM: {directory}")
        print(f"{'=' * 70}")

        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")

        files = []
        directory_path = Path(directory)

        # Find all files
        if recursive:
            file_paths = list(directory_path.rglob('*'))
        else:
            file_paths = list(directory_path.glob('*'))

        # Filter for files only
        file_paths = [p for p in file_paths if p.is_file()]

        print(f"Found {len(file_paths)} total files")
        print(f"Filtering for supported types: {self.supported_extensions}")

        # Process files
        for i, filepath in enumerate(file_paths):
            if max_files and len(files) >= max_files:
                print(f"\nReached max_files limit: {max_files}")
                break

            # Check if supported
            if filepath.suffix.lower() not in self.supported_extensions:
                self.files_skipped += 1
                continue

            # Progress indicator
            if (i + 1) % 100 == 0:
                print(f"  Processing file {i + 1}/{len(file_paths)}...", end='\r')

            # Load file
            try:
                file_meta = self._load_single_file(filepath)
                if file_meta:
                    files.append(file_meta)
                    self.files_loaded += 1
            except Exception as e:
                self.errors.append((str(filepath), str(e)))
                self.files_skipped += 1

        # Summary
        print(f"\n{'=' * 70}")
        print(f"LOADING COMPLETE")
        print(f"{'=' * 70}")
        print(f"✓ Successfully loaded: {self.files_loaded} files")
        print(f"✗ Skipped/Errors:      {self.files_skipped} files")
        if self.errors:
            print(f"\nFirst 5 errors:")
            for filepath, error in self.errors[:5]:
                print(f"  {filepath}: {error}")
        print(f"{'=' * 70}\n")

        return files

    def _load_single_file(self, filepath: Path) -> Optional[FileMetadata]:
        """
        Load a single file and extract metadata

        Args:
            filepath: Path to file

        Returns:
            FileMetadata object or None if failed
        """
        try:
            # Get file stats from OS
            stat = os.stat(filepath)

            # Extract content based on file type
            content = self._extract_content(filepath)

            # Skip empty files
            if not content or len(content.strip()) == 0:
                return None

            # Get owner (Unix/Linux only)
            try:
                import pwd
                owner = pwd.getpwuid(stat.st_uid).pw_name
            except:
                owner = "unknown"

            return FileMetadata(
                filename=filepath.name,
                size=stat.st_size,
                content=content,
                permissions=stat.st_mode & 0o777,  # Extract permission bits
                path=str(filepath),
                modified_time=stat.st_mtime,
                owner=owner
            )

        except Exception as e:
            raise Exception(f"Failed to load file: {e}")

    def _extract_content(self, filepath: Path) -> str:
        """
        Extract text content from file based on type

        Args:
            filepath: Path to file

        Returns:
            Extracted text content
        """
        extension = filepath.suffix.lower()

        # Plain text files
        if extension in {'.txt', '.text', '.log', '.md', '.markdown',
                         '.csv', '.tsv', '.html', '.htm'}:
            return self._read_text_file(filepath)

        # PDF files
        elif extension == '.pdf':
            if not HAS_PDF:
                return ""
            return self._read_pdf_file(filepath)

        # Word documents
        elif extension in {'.docx', '.doc'}:
            if extension == '.docx' and HAS_DOCX:
                return self._read_docx_file(filepath)
            else:
                return ""  # .doc (old format) not supported

        # Email files
        elif extension in {'.eml', '.msg'}:
            return self._read_email_file(filepath)

        else:
            return ""

    def _read_text_file(self, filepath: Path) -> str:
        """Read plain text file"""
        try:
            # Try UTF-8 first
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Fallback to latin-1
            try:
                with open(filepath, 'r', encoding='latin-1') as f:
                    return f.read()
            except:
                # Last resort: binary read and decode with errors='ignore'
                with open(filepath, 'rb') as f:
                    return f.read().decode('utf-8', errors='ignore')

    def _read_pdf_file(self, filepath: Path) -> str:
        """Extract text from PDF"""
        try:
            with open(filepath, 'rb') as f:
                reader = pypdf.PdfReader(f)
                text = ""

                # Extract from all pages
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

                return text
        except Exception as e:
            # PDF might be corrupted or encrypted
            return ""

    def _read_docx_file(self, filepath: Path) -> str:
        """Extract text from DOCX"""
        try:
            doc = docx.Document(filepath)
            paragraphs = [para.text for para in doc.paragraphs]
            return "\n".join(paragraphs)
        except Exception as e:
            return ""

    def _read_email_file(self, filepath: Path) -> str:
        """Extract text from email file (.eml)"""
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                msg = email.message_from_file(f)

                # Extract headers
                subject = msg.get('Subject', '')
                from_addr = msg.get('From', '')
                to_addr = msg.get('To', '')
                date = msg.get('Date', '')

                # Extract body
                body = ""
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == "text/plain":
                            payload = part.get_payload(decode=True)
                            if payload:
                                body = payload.decode('utf-8', errors='ignore')
                                break
                else:
                    payload = msg.get_payload(decode=True)
                    if payload:
                        body = payload.decode('utf-8', errors='ignore')

                # Combine
                email_text = f"""
Subject: {subject}
From: {from_addr}
To: {to_addr}
Date: {date}

{body}
"""
                return email_text

        except Exception as e:
            return ""
