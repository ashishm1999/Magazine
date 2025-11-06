"""
Environmental Context Provider
Handles weather and lighting-based contextual information.
"""

import logging
from typing import Dict, Any, List, Optional
import cv2
import numpy as np


logger = logging.getLogger(__name__)


class EnvironmentalContext:
    """
    Provides environmental context (weather, lighting) for road work detection.
    """

    def __init__(
        self,
        weather_api_key: Optional[str] = None,
        low_light_threshold: int = 50,
    ):
        """
        Initialize environmental context provider.

        Args:
            weather_api_key: API key for weather service (optional)
            low_light_threshold: Brightness threshold for low light detection (0-255)
        """
        self.weather_api_key = weather_api_key
        self.low_light_threshold = low_light_threshold

    def analyze_lighting(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze lighting conditions in an image.

        Args:
            image: Input image (BGR or RGB)

        Returns:
            Dictionary with lighting analysis
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Calculate brightness metrics
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)

        # Determine lighting condition
        if mean_brightness < self.low_light_threshold:
            lighting_condition = "low_light"
            confidence_modifier = 0.85  # Reduce confidence in low light
        elif mean_brightness > 200:
            lighting_condition = "overexposed"
            confidence_modifier = 0.9  # Slightly reduce for overexposure
        elif std_brightness < 20:
            lighting_condition = "low_contrast"
            confidence_modifier = 0.9  # Reduce for low contrast
        else:
            lighting_condition = "good"
            confidence_modifier = 1.0

        return {
            "mean_brightness": float(mean_brightness),
            "std_brightness": float(std_brightness),
            "lighting_condition": lighting_condition,
            "confidence_modifier": confidence_modifier,
        }

    def get_weather_context(
        self,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get weather context for a location.
        Note: Requires weather API key for live data.

        Args:
            latitude: Location latitude
            longitude: Location longitude

        Returns:
            Dictionary with weather context
        """
        # Placeholder for weather API integration
        # In production, you would integrate with OpenWeatherMap, Weather.gov, etc.

        if not self.weather_api_key or latitude is None or longitude is None:
            return {
                "weather_available": False,
                "condition": "unknown",
                "confidence_modifier": 1.0,
            }

        # TODO: Implement actual weather API call
        # For now, return placeholder
        return {
            "weather_available": False,
            "condition": "unknown",
            "temperature": None,
            "precipitation": None,
            "visibility": None,
            "confidence_modifier": 1.0,
        }

    def get_context(
        self,
        image: Optional[np.ndarray] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Get comprehensive environmental context.

        Args:
            image: Input image for lighting analysis
            latitude: Location latitude for weather
            longitude: Location longitude for weather

        Returns:
            Dictionary with environmental context
        """
        context = {
            "lighting": None,
            "weather": None,
            "confidence_modifier": 1.0,
        }

        # Analyze lighting if image provided
        if image is not None:
            lighting = self.analyze_lighting(image)
            context["lighting"] = lighting
            context["confidence_modifier"] *= lighting["confidence_modifier"]

        # Get weather context if location provided
        if latitude is not None and longitude is not None:
            weather = self.get_weather_context(latitude, longitude)
            context["weather"] = weather
            context["confidence_modifier"] *= weather["confidence_modifier"]

        logger.debug(f"Environmental context: {context}")
        return context

    def apply_context(
        self,
        detections: List[Dict[str, Any]],
        image: Optional[np.ndarray] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Apply environmental context to modify detection confidence.

        Args:
            detections: List of detections
            image: Input image for lighting analysis
            latitude: Location latitude
            longitude: Location longitude

        Returns:
            Modified detections with environmental context applied
        """
        context = self.get_context(image, latitude, longitude)
        modifier = context["confidence_modifier"]

        modified_detections = []
        for detection in detections:
            modified = detection.copy()
            original_confidence = detection.get(
                "original_confidence", detection["confidence"]
            )
            modified["confidence"] = min(1.0, modified["confidence"] * modifier)
            modified["environmental_context"] = context
            if "original_confidence" not in modified:
                modified["original_confidence"] = original_confidence
            modified_detections.append(modified)

        return modified_detections
