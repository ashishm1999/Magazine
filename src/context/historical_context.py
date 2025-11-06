"""
Historical Context Provider
Maintains detection history for pattern recognition and confidence boosting.
"""

import logging
from typing import Dict, Any, List
from collections import deque
from datetime import datetime


logger = logging.getLogger(__name__)


class HistoricalContext:
    """
    Maintains historical detection data to identify patterns and boost confidence
    for repeated detections at similar locations.
    """

    def __init__(
        self,
        memory_size: int = 100,
        repeat_detection_boost: float = 0.1,
    ):
        """
        Initialize historical context provider.

        Args:
            memory_size: Maximum number of detections to remember
            repeat_detection_boost: Confidence boost for repeated detections
        """
        self.memory_size = memory_size
        self.repeat_detection_boost = repeat_detection_boost
        self.detection_history = deque(maxlen=memory_size)

    def add_detection(
        self,
        detection: Dict[str, Any],
        timestamp: datetime = None,
        location: tuple = None,
    ):
        """
        Add a detection to history.

        Args:
            detection: Detection dictionary
            timestamp: Detection timestamp (defaults to now)
            location: Location coordinates (lat, lon)
        """
        if timestamp is None:
            timestamp = datetime.now()

        history_entry = {
            "detection": detection,
            "timestamp": timestamp,
            "location": location,
            "class_name": detection.get("class_name"),
            "confidence": detection.get("confidence"),
        }

        self.detection_history.append(history_entry)
        logger.debug(f"Added detection to history: {detection.get('class_name')}")

    def get_similar_detections(
        self,
        class_name: str,
        location: tuple = None,
        location_threshold: float = 0.01,  # ~1km
    ) -> List[Dict[str, Any]]:
        """
        Find similar detections in history.

        Args:
            class_name: Class to search for
            location: Current location (lat, lon)
            location_threshold: Maximum distance for location matching (degrees)

        Returns:
            List of similar historical detections
        """
        similar = []

        for entry in self.detection_history:
            # Check class match
            if entry["class_name"] != class_name:
                continue

            # Check location match if provided
            if location and entry["location"]:
                lat1, lon1 = location
                lat2, lon2 = entry["location"]
                distance = ((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2) ** 0.5

                if distance <= location_threshold:
                    similar.append(entry)
            else:
                # No location filtering
                similar.append(entry)

        return similar

    def get_context(
        self,
        detection: Dict[str, Any] = None,
        location: tuple = None,
    ) -> Dict[str, Any]:
        """
        Get historical context for a detection.

        Args:
            detection: Current detection to analyze
            location: Current location (lat, lon)

        Returns:
            Dictionary with historical context
        """
        if not detection:
            return {
                "total_detections": len(self.detection_history),
                "similar_detections": 0,
                "confidence_modifier": 1.0,
            }

        class_name = detection.get("class_name")
        similar = self.get_similar_detections(class_name, location)

        # Calculate confidence modifier based on detection frequency
        num_similar = len(similar)
        confidence_modifier = 1.0

        if num_similar > 0:
            # Boost confidence for repeated detections
            confidence_modifier = 1.0 + min(
                num_similar * self.repeat_detection_boost, 0.3
            )  # Cap at 30% boost

        context = {
            "total_detections": len(self.detection_history),
            "similar_detections": num_similar,
            "confidence_modifier": confidence_modifier,
            "has_history": num_similar > 0,
        }

        logger.debug(f"Historical context: {context}")
        return context

    def apply_context(
        self,
        detections: List[Dict[str, Any]],
        location: tuple = None,
    ) -> List[Dict[str, Any]]:
        """
        Apply historical context to modify detection confidence.

        Args:
            detections: List of detections
            location: Current location (lat, lon)

        Returns:
            Modified detections with historical context applied
        """
        modified_detections = []

        for detection in detections:
            context = self.get_context(detection, location)
            modifier = context["confidence_modifier"]

            modified = detection.copy()
            original_confidence = detection.get(
                "original_confidence", detection["confidence"]
            )
            modified["confidence"] = min(1.0, modified["confidence"] * modifier)
            modified["historical_context"] = context
            if "original_confidence" not in modified:
                modified["original_confidence"] = original_confidence

            modified_detections.append(modified)

            # Add to history
            self.add_detection(modified, location=location)

        return modified_detections

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about detection history.

        Returns:
            Dictionary with history statistics
        """
        if not self.detection_history:
            return {
                "total_detections": 0,
                "unique_classes": 0,
                "class_distribution": {},
            }

        class_counts = {}
        for entry in self.detection_history:
            class_name = entry["class_name"]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        return {
            "total_detections": len(self.detection_history),
            "unique_classes": len(class_counts),
            "class_distribution": class_counts,
            "oldest_detection": self.detection_history[0]["timestamp"].isoformat()
            if self.detection_history
            else None,
            "newest_detection": self.detection_history[-1]["timestamp"].isoformat()
            if self.detection_history
            else None,
        }

    def clear_history(self):
        """Clear all detection history."""
        self.detection_history.clear()
        logger.info("Detection history cleared")
