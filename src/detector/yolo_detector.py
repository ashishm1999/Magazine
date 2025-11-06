"""
YOLO Detector Wrapper
Handles YOLO model loading and inference for road work detection.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import numpy as np
import cv2
from ultralytics import YOLO


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLODetector:
    """
    Wrapper class for YOLO object detection with road work focus.
    """

    def __init__(
        self,
        model_type: str = "yolov8n",
        custom_weights: Optional[str] = None,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        img_size: int = 640,
        target_classes: Optional[List[str]] = None,
    ):
        """
        Initialize YOLO detector.

        Args:
            model_type: YOLO model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
            custom_weights: Path to custom trained weights
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on ('cpu', 'cuda', 'mps')
            img_size: Input image size
            target_classes: List of class names to focus on
        """
        self.model_type = model_type
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.img_size = img_size
        self.target_classes = target_classes or []

        # Load model
        logger.info(f"Loading YOLO model: {model_type}")
        if custom_weights and Path(custom_weights).exists():
            logger.info(f"Using custom weights: {custom_weights}")
            self.model = YOLO(custom_weights)
        else:
            self.model = YOLO(f"{model_type}.pt")

        # Move model to device
        self.model.to(device)
        logger.info(f"Model loaded on device: {device}")

        # Get class names from model
        self.class_names = self.model.names
        logger.info(f"Model trained on {len(self.class_names)} classes")

    def detect(
        self,
        image: Union[str, np.ndarray, Path],
        conf_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform object detection on an image.

        Args:
            image: Input image (path or numpy array)
            conf_threshold: Override confidence threshold for this detection

        Returns:
            List of detection dictionaries with keys:
                - class_id: Class ID
                - class_name: Class name
                - confidence: Detection confidence
                - bbox: Bounding box [x1, y1, x2, y2]
                - center: Center point [x, y]
        """
        conf = conf_threshold or self.confidence_threshold

        # Run inference
        results = self.model.predict(
            image,
            conf=conf,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            verbose=False,
        )

        detections = []

        # Process results
        for result in results:
            boxes = result.boxes

            for box in boxes:
                class_id = int(box.cls[0])
                class_name = self.class_names[class_id]
                confidence = float(box.conf[0])

                # Filter by target classes if specified
                if self.target_classes and class_name not in self.target_classes:
                    continue

                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Calculate center point
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                    "center": [center_x, center_y],
                }

                detections.append(detection)

        logger.info(f"Detected {len(detections)} objects")
        return detections

    def detect_batch(
        self,
        images: List[Union[str, np.ndarray, Path]],
        conf_threshold: Optional[float] = None,
    ) -> List[List[Dict[str, Any]]]:
        """
        Perform batch detection on multiple images.

        Args:
            images: List of input images
            conf_threshold: Override confidence threshold

        Returns:
            List of detection lists for each image
        """
        all_detections = []

        for image in images:
            detections = self.detect(image, conf_threshold)
            all_detections.append(detections)

        return all_detections

    def annotate_image(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        draw_boxes: bool = True,
        draw_labels: bool = True,
        draw_confidence: bool = True,
        color: tuple = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Annotate image with detection results.

        Args:
            image: Input image (numpy array)
            detections: List of detection dictionaries
            draw_boxes: Draw bounding boxes
            draw_labels: Draw class labels
            draw_confidence: Draw confidence scores
            color: Box color (B, G, R)
            thickness: Line thickness

        Returns:
            Annotated image
        """
        annotated = image.copy()

        for detection in detections:
            x1, y1, x2, y2 = map(int, detection["bbox"])
            class_name = detection["class_name"]
            confidence = detection["confidence"]

            if draw_boxes:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            if draw_labels or draw_confidence:
                label_parts = []
                if draw_labels:
                    label_parts.append(class_name)
                if draw_confidence:
                    label_parts.append(f"{confidence:.2f}")

                label = " ".join(label_parts)

                # Calculate label size and position
                (label_w, label_h), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )

                # Draw label background
                cv2.rectangle(
                    annotated,
                    (x1, y1 - label_h - baseline - 5),
                    (x1 + label_w, y1),
                    color,
                    -1,
                )

                # Draw label text
                cv2.putText(
                    annotated,
                    label,
                    (x1, y1 - baseline - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )

        return annotated

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model information
        """
        return {
            "model_type": self.model_type,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "img_size": self.img_size,
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "target_classes": self.target_classes,
        }
