from __future__ import annotations

from typing import Optional

# Minimal magic byte detection to avoid heavy dependencies
# Extend as needed

def detect_mime_type(data: bytes) -> str:
    """Guess a MIME type from magic bytes.

    Returns a lowercase mime type string like 'image/jpeg', 'audio/mpeg',
    'application/pdf' when recognized; otherwise 'application/octet-stream'.
    """
    if not data or len(data) < 4:
        return "application/octet-stream"

    b0, b1, b2, b3 = data[0], data[1], data[2], data[3]

    # PDF: %PDF
    if data[:4] == b"%PDF":
        return "application/pdf"

    # JPEG: FF D8 FF
    if data[:3] == b"\xFF\xD8\xFF":
        return "image/jpeg"

    # PNG: 89 50 4E 47
    if data[:4] == b"\x89PNG":
        return "image/png"

    # GIF: GIF87a / GIF89a
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"

    # WebP: RIFF....WEBP
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"

    # MP3: ID3 or frame sync FF FB / F3 / F2
    if data[:3] == b"ID3" or (b0 == 0xFF and (b1 & 0xE0) == 0xE0):
        return "audio/mpeg"

    # WAV: RIFF....WAVE
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"

    # OGG: OggS
    if data[:4] == b"OggS":
        return "audio/ogg"

    # FLAC: fLaC
    if data[:4] == b"fLaC":
        return "audio/flac"

    # AIFF: FORM....AIFF
    if len(data) >= 12 and data[:4] == b"FORM" and data[8:12] == b"AIFF":
        return "audio/aiff"

    # M4A: MP4 audio container
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"M4A ", b"M4B "):
        return "audio/mp4"

    # AAC/ADTS: 0xFFF sync (overlaps with MP3 detection); keep as generic AAC fallback
    if b0 == 0xFF and (b1 & 0xF0) == 0xF0:
        return "audio/aac"

    # ZIP archives (including DOCX, XLSX, PPTX, ODT, etc.)
    if data[:4] == b"PK\x03\x04" or data[:4] == b"PK\x05\x06":
        return "application/zip"

    # MP4/MOV video: ftyp box - check specific brands
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"qt  ", b"QTFF"):  # QuickTime formats
            return "video/quicktime"
        else:  # MP4 and variants (isom, mp41, mp42, etc.)
            return "video/mp4"

    # AVI video: RIFF....AVI 
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "video/avi"

    # WEBM video: EBML header with webm doctype
    if (len(data) >= 32 and data[:4] == b"\x1A\x45\xDF\xA3" and 
        b"webm" in data[:32]):
        return "video/webm"

    # TIFF: little-endian (II) or big-endian (MM)
    if data[:4] == b"II*\x00" or data[:4] == b"MM\x00*":
        return "image/tiff"

    # BMP
    if data[:2] == b"BM":
        return "image/bmp"

    # HEIC (High Efficiency Image Container) - iPhone photos
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix"):
        return "image/heic"

    # HEIF (High Efficiency Image Format) - broader HEIF family
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in (b"mif1", b"heif"):
        return "image/heif"

    # SQLite database
    if data[:16] == b"SQLite format 3\x00":
        return "application/x-sqlite3"

    # GZIP
    if data[:2] == b"\x1f\x8b":
        return "application/gzip"

    return "application/octet-stream"
