"""
Visualization utilities for detection results
"""

import cv2
import numpy as np
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def visualize_detections(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    show_context: bool = False,
    figsize: tuple = (12, 8),
) -> None:
    """
    Visualize detections using matplotlib.

    Args:
        image: Input image (BGR)
        detections: List of detections
        show_context: Show context information
        figsize: Figure size
    """
    # Convert BGR to RGB for matplotlib
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(image_rgb)

    # Plot each detection
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        class_name = detection["class_name"]
        confidence = detection["confidence"]

        # Create rectangle
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)

        # Add label
        label = f"{class_name} {confidence:.2f}"

        # Add context info if available
        if show_context:
            context_info = []
            if "original_confidence" in detection:
                orig_conf = detection["original_confidence"]
                context_info.append(f"orig: {orig_conf:.2f}")

            if context_info:
                label += "\n" + ", ".join(context_info)

        ax.text(
            x1,
            y1 - 5,
            label,
            color="white",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lime", alpha=0.7),
        )

    ax.axis("off")
    plt.tight_layout()
    plt.show()


def create_detection_summary(
    detections: List[Dict[str, Any]],
    include_context: bool = False,
) -> str:
    """
    Create a text summary of detections.

    Args:
        detections: List of detections
        include_context: Include context information

    Returns:
        Summary string
    """
    if not detections:
        return "No detections found."

    summary = f"Found {len(detections)} detection(s):\n\n"

    for i, detection in enumerate(detections, 1):
        class_name = detection["class_name"]
        confidence = detection["confidence"]
        bbox = detection["bbox"]

        summary += f"{i}. {class_name}\n"
        summary += f"   Confidence: {confidence:.3f}\n"
        summary += f"   BBox: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]\n"

        if include_context:
            if "original_confidence" in detection:
                orig = detection["original_confidence"]
                change = confidence - orig
                summary += f"   Original confidence: {orig:.3f} (change: {change:+.3f})\n"

            if "temporal_context" in detection:
                temporal = detection["temporal_context"]
                summary += f"   Time period: {temporal.get('time_period', 'N/A')}\n"

            if "spatial_context" in detection:
                spatial = detection["spatial_context"]
                if spatial.get("in_construction_zone"):
                    summary += f"   Location: In construction zone\n"

        summary += "\n"

    return summary
