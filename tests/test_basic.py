"""
Basic tests for YOLO Road Work Detection
"""

import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.context import TemporalContext, SpatialContext, HistoricalContext
from src.utils.config_loader import load_config, get_default_config
from datetime import datetime


class TestConfiguration:
    """Test configuration loading"""

    def test_default_config(self):
        """Test default configuration generation"""
        config = get_default_config()
        assert config is not None
        assert "model" in config
        assert "context" in config
        assert "output" in config

    def test_config_structure(self):
        """Test configuration has required structure"""
        config = get_default_config()
        assert config["model"]["type"] == "yolov8n"
        assert config["context"]["enabled"] is True


class TestTemporalContext:
    """Test temporal context provider"""

    def test_morning_hours(self):
        """Test morning work hours boost confidence"""
        temporal = TemporalContext()
        morning = datetime(2024, 1, 15, 8, 0)  # Monday 8 AM
        context = temporal.get_context(morning)

        assert context["time_period"] == "morning"
        assert context["is_high_probability"] is True
        assert context["confidence_modifier"] > 1.0

    def test_night_hours(self):
        """Test night hours reduce confidence"""
        temporal = TemporalContext()
        night = datetime(2024, 1, 15, 23, 0)  # Monday 11 PM
        context = temporal.get_context(night)

        assert context["time_period"] == "night"
        assert context["is_low_probability"] is True
        assert context["confidence_modifier"] < 1.0

    def test_weekend(self):
        """Test weekend reduces confidence"""
        temporal = TemporalContext()
        weekend = datetime(2024, 1, 20, 14, 0)  # Saturday 2 PM
        context = temporal.get_context(weekend)

        assert context["is_weekend"] is True
        assert context["confidence_modifier"] <= 1.0


class TestSpatialContext:
    """Test spatial context provider"""

    def test_add_zone(self):
        """Test adding construction zone"""
        spatial = SpatialContext()
        spatial.add_construction_zone(
            name="Test Zone",
            latitude=37.7749,
            longitude=-122.4194,
            radius_km=1.0,
        )

        zones = spatial.get_zones()
        assert len(zones) == 1
        assert zones[0]["name"] == "Test Zone"

    def test_in_zone_detection(self):
        """Test detection within construction zone"""
        spatial = SpatialContext()
        spatial.add_construction_zone(
            name="Test Zone",
            latitude=37.7749,
            longitude=-122.4194,
            radius_km=1.0,
        )

        # Point very close to zone center
        context = spatial.get_context(latitude=37.7749, longitude=-122.4194)

        assert context["in_construction_zone"] is True
        assert context["confidence_modifier"] > 1.0


class TestHistoricalContext:
    """Test historical context provider"""

    def test_add_detection(self):
        """Test adding detection to history"""
        historical = HistoricalContext()

        detection = {
            "class_name": "truck",
            "confidence": 0.8,
            "bbox": [100, 100, 200, 200],
        }

        historical.add_detection(detection)
        stats = historical.get_statistics()

        assert stats["total_detections"] == 1

    def test_similar_detections_boost(self):
        """Test repeated detections boost confidence"""
        historical = HistoricalContext()

        detection = {
            "class_name": "truck",
            "confidence": 0.7,
            "bbox": [100, 100, 200, 200],
        }

        # Add same detection multiple times
        for _ in range(5):
            historical.add_detection(detection)

        # Get context for similar detection
        context = historical.get_context(detection)

        assert context["similar_detections"] > 0
        assert context["confidence_modifier"] > 1.0


class TestDetection:
    """Test detection functionality"""

    def test_detection_structure(self):
        """Test detection dictionary structure"""
        detection = {
            "class_id": 0,
            "class_name": "car",
            "confidence": 0.85,
            "bbox": [100, 100, 200, 200],
            "center": [150, 150],
        }

        assert "class_name" in detection
        assert "confidence" in detection
        assert "bbox" in detection
        assert len(detection["bbox"]) == 4


def test_imports():
    """Test that all modules can be imported"""
    from src.detector import YOLODetector
    from src.context import ContextManager
    from src.pipeline import RoadWorkDetectionPipeline
    from src.utils.config_loader import load_config
    from src.utils.image_utils import load_image, save_image

    assert YOLODetector is not None
    assert ContextManager is not None
    assert RoadWorkDetectionPipeline is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
