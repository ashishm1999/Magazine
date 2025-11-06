"""
Temporal Context Provider
Handles time-based contextual information for road work detection.
"""

import logging
from datetime import datetime, time
from typing import Dict, Any, List, Tuple
import pytz


logger = logging.getLogger(__name__)


class TemporalContext:
    """
    Provides temporal context for road work detection.
    Road work is more likely during certain hours and days.
    """

    def __init__(
        self,
        high_probability_hours: List[Tuple[int, int]] = None,
        low_probability_hours: List[Tuple[int, int]] = None,
        timezone: str = "UTC",
    ):
        """
        Initialize temporal context provider.

        Args:
            high_probability_hours: Time ranges when road work is more likely [(start, end), ...]
            low_probability_hours: Time ranges when road work is less likely
            timezone: Timezone for temporal analysis
        """
        self.high_probability_hours = high_probability_hours or [
            (6, 10),   # Morning
            (14, 18),  # Afternoon
        ]
        self.low_probability_hours = low_probability_hours or [
            (22, 6),   # Night
        ]
        self.timezone = pytz.timezone(timezone)

    def get_context(self, timestamp: datetime = None) -> Dict[str, Any]:
        """
        Get temporal context for a given timestamp.

        Args:
            timestamp: Timestamp to analyze (defaults to now)

        Returns:
            Dictionary with temporal context information
        """
        if timestamp is None:
            timestamp = datetime.now(self.timezone)
        elif timestamp.tzinfo is None:
            timestamp = self.timezone.localize(timestamp)

        hour = timestamp.hour
        day_of_week = timestamp.weekday()  # 0 = Monday, 6 = Sunday
        is_weekend = day_of_week >= 5

        # Determine if current time is in high/low probability period
        is_high_probability = any(
            self._is_hour_in_range(hour, start, end)
            for start, end in self.high_probability_hours
        )

        is_low_probability = any(
            self._is_hour_in_range(hour, start, end)
            for start, end in self.low_probability_hours
        )

        # Calculate temporal confidence modifier
        confidence_modifier = 1.0
        if is_high_probability and not is_weekend:
            confidence_modifier = 1.2  # Boost confidence during work hours
        elif is_low_probability or is_weekend:
            confidence_modifier = 0.8  # Reduce confidence during off hours

        context = {
            "timestamp": timestamp.isoformat(),
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_high_probability": is_high_probability,
            "is_low_probability": is_low_probability,
            "confidence_modifier": confidence_modifier,
            "time_period": self._get_time_period(hour),
        }

        logger.debug(f"Temporal context: {context}")
        return context

    def _is_hour_in_range(self, hour: int, start: int, end: int) -> bool:
        """
        Check if hour is within a time range (handles overnight ranges).

        Args:
            hour: Hour to check (0-23)
            start: Start hour
            end: End hour

        Returns:
            True if hour is in range
        """
        if start <= end:
            return start <= hour < end
        else:
            # Overnight range (e.g., 22 to 6)
            return hour >= start or hour < end

    def _get_time_period(self, hour: int) -> str:
        """
        Get descriptive time period for an hour.

        Args:
            hour: Hour (0-23)

        Returns:
            Time period description
        """
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 21:
            return "evening"
        else:
            return "night"

    def apply_context(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply temporal context to modify detection confidence.

        Args:
            detections: List of detections

        Returns:
            Modified detections with temporal context applied
        """
        context = self.get_context()
        modifier = context["confidence_modifier"]

        modified_detections = []
        for detection in detections:
            modified = detection.copy()
            original_confidence = detection["confidence"]
            modified["confidence"] = min(1.0, original_confidence * modifier)
            modified["temporal_context"] = context
            modified["original_confidence"] = original_confidence
            modified_detections.append(modified)

        return modified_detections
