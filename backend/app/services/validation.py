import io
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.config import settings

ALLOWED_FORMATS = {"JPEG", "JPG", "PNG"}
MIN_DIMENSION = 32
MAX_DIMENSION = 8000


async def validate_and_decode_image(file: UploadFile) -> Image.Image:
    """Validate uploaded file bytes, format, size, and pixel dimensions."""
    if file is None:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    try:
        probe = Image.open(io.BytesIO(raw_bytes))
        probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Corrupted or invalid image content: {exc}",
        )

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        detected_format = (img.format or "").upper()
        if detected_format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported image format '{detected_format}'. Only JPG, JPEG, and PNG are supported.",
            )
        img.load()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to decode image pixels: {exc}")

    width, height = img.size
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions ({width}x{height}) are too small. Minimum size is {MIN_DIMENSION}x{MIN_DIMENSION}.",
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions ({width}x{height}) exceed maximum allowed {MAX_DIMENSION}x{MAX_DIMENSION}.",
        )

    return img.convert("RGB")
