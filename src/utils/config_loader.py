"""
Configuration loading utilities
"""

import yaml
from pathlib import Path
from typing import Dict, Any
import logging


logger = logging.getLogger(__name__)


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file (defaults to config/config.yaml)

    Returns:
        Configuration dictionary
    """
    if config_path is None:
        # Default to config/config.yaml relative to project root
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        logger.warning(f"Config file not found: {config_path}, using defaults")
        return get_default_config()

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}, using defaults")
        return get_default_config()


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration.

    Returns:
        Default configuration dictionary
    """
    return {
        "model": {
            "type": "yolov8n",
            "custom_weights": None,
            "confidence_threshold": 0.25,
            "iou_threshold": 0.45,
            "device": "cpu",
            "img_size": 640,
        },
        "detection": {
            "target_classes": ["person", "truck", "car"],
            "roadwork_keywords": ["construction", "barrier", "cone", "worker"],
        },
        "context": {
            "enabled": True,
            "temporal": {"enabled": True},
            "spatial": {"enabled": True, "construction_zones": []},
            "environmental": {"enabled": True, "low_light_threshold": 50},
            "historical": {
                "enabled": True,
                "memory_size": 100,
                "repeat_detection_boost": 0.1,
            },
        },
        "output": {
            "save_images": True,
            "save_json": True,
            "output_dir": "data/output",
            "draw_boxes": True,
            "draw_labels": True,
            "draw_confidence": True,
        },
        "processing": {
            "batch_size": 1,
            "frame_skip": 1,
            "max_frames": 0,
        },
    }
