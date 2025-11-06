"""
Context Manager
Coordinates all context providers for comprehensive detection enhancement.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
from datetime import datetime

from .temporal_context import TemporalContext
from .spatial_context import SpatialContext
from .environmental_context import EnvironmentalContext
from .historical_context import HistoricalContext


logger = logging.getLogger(__name__)


class ContextManager:
    """
    Manages and coordinates all context providers to enhance detection results.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize context manager with configuration.

        Args:
            config: Configuration dictionary with context settings
        """
        self.config = config
        self.enabled = config.get("enabled", True)

        # Initialize context providers
        temporal_config = config.get("temporal", {})
        spatial_config = config.get("spatial", {})
        environmental_config = config.get("environmental", {})
        historical_config = config.get("historical", {})

        self.temporal = None
        self.spatial = None
        self.environmental = None
        self.historical = None

        if temporal_config.get("enabled", True):
            self.temporal = TemporalContext(
                high_probability_hours=temporal_config.get("high_probability_hours"),
                low_probability_hours=temporal_config.get("low_probability_hours"),
            )
            logger.info("Temporal context enabled")

        if spatial_config.get("enabled", True):
            self.spatial = SpatialContext(
                construction_zones=spatial_config.get("construction_zones", [])
            )
            logger.info("Spatial context enabled")

        if environmental_config.get("enabled", True):
            self.environmental = EnvironmentalContext(
                weather_api_key=environmental_config.get("weather_api_key"),
                low_light_threshold=environmental_config.get("low_light_threshold", 50),
            )
            logger.info("Environmental context enabled")

        if historical_config.get("enabled", True):
            self.historical = HistoricalContext(
                memory_size=historical_config.get("memory_size", 100),
                repeat_detection_boost=historical_config.get(
                    "repeat_detection_boost", 0.1
                ),
            )
            logger.info("Historical context enabled")

    def apply_context(
        self,
        detections: List[Dict[str, Any]],
        image: Optional[np.ndarray] = None,
        timestamp: Optional[datetime] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Apply all enabled context providers to detections.

        Args:
            detections: List of raw detections
            image: Input image for environmental context
            timestamp: Detection timestamp for temporal context
            latitude: Location latitude for spatial context
            longitude: Location longitude for spatial context

        Returns:
            Enhanced detections with context applied
        """
        if not self.enabled or not detections:
            return detections

        enhanced = detections.copy()
        location = (latitude, longitude) if latitude and longitude else None

        logger.info(f"Applying context to {len(detections)} detections")

        # Apply temporal context
        if self.temporal:
            enhanced = self.temporal.apply_context(enhanced)
            logger.debug("Temporal context applied")

        # Apply spatial context
        if self.spatial and location:
            enhanced = self.spatial.apply_context(enhanced, latitude, longitude)
            logger.debug("Spatial context applied")

        # Apply environmental context
        if self.environmental:
            enhanced = self.environmental.apply_context(
                enhanced, image, latitude, longitude
            )
            logger.debug("Environmental context applied")

        # Apply historical context
        if self.historical:
            enhanced = self.historical.apply_context(enhanced, location)
            logger.debug("Historical context applied")

        # Log confidence changes
        for orig, enhanced_det in zip(detections, enhanced):
            orig_conf = orig["confidence"]
            new_conf = enhanced_det["confidence"]
            if abs(orig_conf - new_conf) > 0.01:
                logger.info(
                    f"Detection {enhanced_det['class_name']}: "
                    f"confidence {orig_conf:.3f} -> {new_conf:.3f}"
                )

        return enhanced

    def get_full_context(
        self,
        image: Optional[np.ndarray] = None,
        timestamp: Optional[datetime] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get comprehensive context information.

        Args:
            image: Input image
            timestamp: Timestamp
            latitude: Latitude
            longitude: Longitude

        Returns:
            Dictionary with all context information
        """
        context = {
            "enabled": self.enabled,
            "temporal": None,
            "spatial": None,
            "environmental": None,
            "historical": None,
        }

        if self.temporal:
            context["temporal"] = self.temporal.get_context(timestamp)

        if self.spatial:
            context["spatial"] = self.spatial.get_context(latitude, longitude)

        if self.environmental:
            context["environmental"] = self.environmental.get_context(
                image, latitude, longitude
            )

        if self.historical:
            context["historical"] = self.historical.get_statistics()

        return context

    def add_construction_zone(
        self, name: str, latitude: float, longitude: float, radius_km: float = 1.0
    ):
        """
        Add a construction zone to spatial context.

        Args:
            name: Zone name
            latitude: Zone latitude
            longitude: Zone longitude
            radius_km: Zone radius in kilometers
        """
        if self.spatial:
            self.spatial.add_construction_zone(name, latitude, longitude, radius_km)
        else:
            logger.warning("Spatial context not enabled, cannot add zone")

    def clear_history(self):
        """Clear historical context."""
        if self.historical:
            self.historical.clear_history()

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics from all context providers.

        Returns:
            Dictionary with statistics
        """
        stats = {
            "enabled": self.enabled,
            "providers": {
                "temporal": self.temporal is not None,
                "spatial": self.spatial is not None,
                "environmental": self.environmental is not None,
                "historical": self.historical is not None,
            },
        }

        if self.historical:
            stats["historical_stats"] = self.historical.get_statistics()

        if self.spatial:
            stats["construction_zones"] = len(self.spatial.get_zones())

        return stats
