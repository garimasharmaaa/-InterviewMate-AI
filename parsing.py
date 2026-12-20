"""Turn an uploaded resume (PDF / text / markdown) into plain text."""

from __future__ import annotations

import io

MAX_BYTES = 5 * 1024 * 1024


class InputError(ValueError):
    """The user's input can't be used. Message is safe to show to the user."""


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_BYTES:
        raise InputError("File is larger than 5 MB.")
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as e:
            raise InputError(f"Couldn't read that PDF ({type(e).__name__}). Paste the resume text instead.") from e
        if len(text.strip()) < 80:
            raise InputError(
                "That PDF has almost no extractable text (it may be a scan or image). Paste the resume text instead."
            )
        return text.strip()
    has_ext = "." in name.rsplit("/", 1)[-1]
    if name.endswith((".txt", ".md", ".markdown")) or not has_ext:
        if b"\x00" in data[:4096]:
            raise InputError("That file looks binary, not text. Use PDF, TXT or MD, or paste the text.")
        try:
            return data.decode("utf-8").strip()
        except UnicodeDecodeError:
            return data.decode("latin-1").strip()
    raise InputError("Unsupported file type. Use PDF, TXT or MD, or paste the text.")
