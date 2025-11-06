"""
Spatial Context Provider
Handles location-based contextual information for road work detection.
"""

import logging
from typing import Dict, Any, List, Tuple, Optional
from geopy.distance import geodesic


logger = logging.getLogger(__name__)


class SpatialContext:
    """
    Provides spatial/geographic context for road work detection.
    Can identify known construction zones and high-activity areas.
    """

    def __init__(
        self,
        construction_zones: List[Dict[str, Any]] = None,
        default_zone_radius: float = 1.0,
    ):
        """
        Initialize spatial context provider.

        Args:
            construction_zones: List of known construction zones
                Each zone: {"name": str, "lat": float, "lon": float, "radius_km": float}
            default_zone_radius: Default radius for zones in kilometers
        """
        self.construction_zones = construction_zones or []
        self.default_zone_radius = default_zone_radius

    def add_construction_zone(
        self,
        name: str,
        latitude: float,
        longitude: float,
        radius_km: float = None,
    ):
        """
        Add a known construction zone.

        Args:
            name: Zone name/description
            latitude: Zone center latitude
            longitude: Zone center longitude
            radius_km: Zone radius in kilometers
        """
        zone = {
            "name": name,
            "lat": latitude,
            "lon": longitude,
            "radius_km": radius_km or self.default_zone_radius,
        }
        self.construction_zones.append(zone)
        logger.info(f"Added construction zone: {name}")

    def get_context(
        self,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get spatial context for a given location.

        Args:
            latitude: Current latitude
            longitude: Current longitude

        Returns:
            Dictionary with spatial context information
        """
        if latitude is None or longitude is None:
            return {
                "location_available": False,
                "in_construction_zone": False,
                "confidence_modifier": 1.0,
                "nearest_zone": None,
            }

        current_location = (latitude, longitude)

        # Find nearest construction zone
        nearest_zone = None
        min_distance = float("inf")
        in_zone = False

        for zone in self.construction_zones:
            zone_location = (zone["lat"], zone["lon"])
            distance = geodesic(current_location, zone_location).kilometers

            if distance < min_distance:
                min_distance = distance
                nearest_zone = {
                    "name": zone["name"],
                    "distance_km": distance,
                }

            if distance <= zone["radius_km"]:
                in_zone = True

        # Calculate confidence modifier based on proximity to construction zones
        confidence_modifier = 1.0
        if in_zone:
            confidence_modifier = 1.3  # Strong boost if in known construction zone
        elif nearest_zone and min_distance < 5:
            # Modest boost if near a construction zone
            confidence_modifier = 1.1

        context = {
            "location_available": True,
            "latitude": latitude,
            "longitude": longitude,
            "in_construction_zone": in_zone,
            "nearest_zone": nearest_zone,
            "confidence_modifier": confidence_modifier,
        }

        logger.debug(f"Spatial context: {context}")
        return context

    def apply_context(
        self,
        detections: List[Dict[str, Any]],
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Apply spatial context to modify detection confidence.

        Args:
            detections: List of detections
            latitude: Current latitude
            longitude: Current longitude

        Returns:
            Modified detections with spatial context applied
        """
        context = self.get_context(latitude, longitude)
        modifier = context["confidence_modifier"]

        modified_detections = []
        for detection in detections:
            modified = detection.copy()
            original_confidence = detection.get(
                "original_confidence", detection["confidence"]
            )
            modified["confidence"] = min(1.0, modified["confidence"] * modifier)
            modified["spatial_context"] = context
            if "original_confidence" not in modified:
                modified["original_confidence"] = original_confidence
            modified_detections.append(modified)

        return modified_detections

    def get_zones(self) -> List[Dict[str, Any]]:
        """
        Get all construction zones.

        Returns:
            List of construction zones
        """
        return self.construction_zones.copy()
