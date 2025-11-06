"""
Image processing utilities
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union, Optional
import logging


logger = logging.getLogger(__name__)


def load_image(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """
    Load an image from file.

    Args:
        image_path: Path to image file

    Returns:
        Image as numpy array (BGR) or None if failed
    """
    image_path = Path(image_path)

    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return None

    try:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return None

        logger.debug(f"Loaded image: {image_path} ({image.shape})")
        return image
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None


def save_image(
    image: np.ndarray,
    output_path: Union[str, Path],
    create_dirs: bool = True,
) -> bool:
    """
    Save an image to file.

    Args:
        image: Image to save (numpy array)
        output_path: Path to save image
        create_dirs: Create parent directories if they don't exist

    Returns:
        True if successful, False otherwise
    """
    output_path = Path(output_path)

    try:
        if create_dirs:
            output_path.parent.mkdir(parents=True, exist_ok=True)

        success = cv2.imwrite(str(output_path), image)

        if success:
            logger.debug(f"Saved image: {output_path}")
        else:
            logger.error(f"Failed to save image: {output_path}")

        return success
    except Exception as e:
        logger.error(f"Error saving image {output_path}: {e}")
        return False


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    max_size: Optional[int] = None,
) -> np.ndarray:
    """
    Resize an image while maintaining aspect ratio.

    Args:
        image: Input image
        width: Target width (optional)
        height: Target height (optional)
        max_size: Maximum dimension size (optional)

    Returns:
        Resized image
    """
    h, w = image.shape[:2]

    if max_size:
        if max(h, w) <= max_size:
            return image

        if w > h:
            width = max_size
            height = int(h * (max_size / w))
        else:
            height = max_size
            width = int(w * (max_size / h))

    elif width and not height:
        height = int(h * (width / w))
    elif height and not width:
        width = int(w * (height / h))
    elif not width and not height:
        return image

    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return resized


def crop_detection(
    image: np.ndarray,
    bbox: list,
    padding: int = 0,
) -> np.ndarray:
    """
    Crop a detection from an image.

    Args:
        image: Source image
        bbox: Bounding box [x1, y1, x2, y2]
        padding: Padding around bounding box

    Returns:
        Cropped image region
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)

    # Add padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    cropped = image[y1:y2, x1:x2]
    return cropped
