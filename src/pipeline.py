"""
Road Work Detection Pipeline
Main pipeline that integrates YOLO detection with context injection.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import json
import numpy as np
import cv2

from .detector import YOLODetector
from .context import ContextManager
from .utils.image_utils import load_image, save_image
from .utils.config_loader import load_config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class RoadWorkDetectionPipeline:
    """
    Complete pipeline for road work detection with context injection.
    """

    def __init__(self, config: Union[str, Dict[str, Any]] = None):
        """
        Initialize the detection pipeline.

        Args:
            config: Configuration dictionary or path to config file
        """
        # Load configuration
        if isinstance(config, str) or config is None:
            self.config = load_config(config)
        else:
            self.config = config

        logger.info("Initializing Road Work Detection Pipeline")

        # Initialize detector
        model_config = self.config.get("model", {})
        detection_config = self.config.get("detection", {})

        self.detector = YOLODetector(
            model_type=model_config.get("type", "yolov8n"),
            custom_weights=model_config.get("custom_weights"),
            confidence_threshold=model_config.get("confidence_threshold", 0.25),
            iou_threshold=model_config.get("iou_threshold", 0.45),
            device=model_config.get("device", "cpu"),
            img_size=model_config.get("img_size", 640),
            target_classes=detection_config.get("target_classes"),
        )

        # Initialize context manager
        context_config = self.config.get("context", {})
        self.context_manager = ContextManager(context_config)

        # Output configuration
        self.output_config = self.config.get("output", {})
        self.output_dir = Path(self.output_config.get("output_dir", "data/output"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Pipeline initialized successfully")

    def process_image(
        self,
        image_path: Union[str, Path],
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        timestamp: Optional[datetime] = None,
        save_output: bool = True,
    ) -> Dict[str, Any]:
        """
        Process a single image for road work detection.

        Args:
            image_path: Path to input image
            latitude: Image location latitude
            longitude: Image location longitude
            timestamp: Image capture timestamp
            save_output: Save annotated image and results

        Returns:
            Dictionary with detection results
        """
        logger.info(f"Processing image: {image_path}")

        # Load image
        image = load_image(image_path)
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return {"error": "Failed to load image"}

        # Get timestamp
        if timestamp is None:
            timestamp = datetime.now()

        # Perform detection
        detections = self.detector.detect(image)
        logger.info(f"Initial detections: {len(detections)}")

        # Apply context injection
        if self.context_manager.enabled and detections:
            detections = self.context_manager.apply_context(
                detections=detections,
                image=image,
                timestamp=timestamp,
                latitude=latitude,
                longitude=longitude,
            )
            logger.info(f"Context-enhanced detections: {len(detections)}")

        # Filter detections by confidence threshold
        final_threshold = self.config["model"]["confidence_threshold"]
        detections = [d for d in detections if d["confidence"] >= final_threshold]
        logger.info(f"Final detections after filtering: {len(detections)}")

        # Prepare results
        results = {
            "image_path": str(image_path),
            "timestamp": timestamp.isoformat(),
            "location": {
                "latitude": latitude,
                "longitude": longitude,
            },
            "detections": detections,
            "num_detections": len(detections),
        }

        # Get full context information
        if self.context_manager.enabled:
            results["context"] = self.context_manager.get_full_context(
                image=image,
                timestamp=timestamp,
                latitude=latitude,
                longitude=longitude,
            )

        # Save outputs
        if save_output:
            self._save_results(image_path, image, results)

        return results

    def process_batch(
        self,
        image_paths: List[Union[str, Path]],
        locations: Optional[List[tuple]] = None,
        save_output: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Process a batch of images.

        Args:
            image_paths: List of image paths
            locations: List of (latitude, longitude) tuples
            save_output: Save outputs for each image

        Returns:
            List of results for each image
        """
        logger.info(f"Processing batch of {len(image_paths)} images")

        if locations is None:
            locations = [None] * len(image_paths)

        results = []
        for image_path, location in zip(image_paths, locations):
            lat, lon = location if location else (None, None)
            result = self.process_image(
                image_path=image_path,
                latitude=lat,
                longitude=lon,
                save_output=save_output,
            )
            results.append(result)

        logger.info(f"Batch processing complete: {len(results)} images processed")
        return results

    def process_video(
        self,
        video_path: Union[str, Path],
        output_video: Optional[str] = None,
        frame_skip: int = 1,
        max_frames: int = 0,
    ) -> Dict[str, Any]:
        """
        Process a video for road work detection.

        Args:
            video_path: Path to input video
            output_video: Path for output video (optional)
            frame_skip: Process every Nth frame
            max_frames: Maximum frames to process (0 for all)

        Returns:
            Dictionary with video processing results
        """
        logger.info(f"Processing video: {video_path}")

        video_path = Path(video_path)
        if not video_path.exists():
            logger.error(f"Video not found: {video_path}")
            return {"error": "Video not found"}

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return {"error": "Failed to open video"}

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

        # Setup output video writer if requested
        writer = None
        if output_video:
            output_path = Path(output_video)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (width, height)
            )

        # Process video
        frame_results = []
        frame_idx = 0
        processed_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Skip frames if needed
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            # Process frame
            detections = self.detector.detect(frame)

            # Apply context
            if self.context_manager.enabled and detections:
                detections = self.context_manager.apply_context(
                    detections=detections,
                    image=frame,
                )

            # Annotate frame
            if self.output_config.get("draw_boxes", True):
                frame = self.detector.annotate_image(
                    frame,
                    detections,
                    draw_boxes=self.output_config.get("draw_boxes", True),
                    draw_labels=self.output_config.get("draw_labels", True),
                    draw_confidence=self.output_config.get("draw_confidence", True),
                )

            # Write frame to output video
            if writer:
                writer.write(frame)

            # Store frame results
            frame_results.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp": frame_idx / fps,
                    "num_detections": len(detections),
                    "detections": detections,
                }
            )

            processed_count += 1
            if max_frames > 0 and processed_count >= max_frames:
                break

            frame_idx += 1

            if frame_idx % 30 == 0:
                logger.info(f"Processed {frame_idx}/{total_frames} frames")

        # Cleanup
        cap.release()
        if writer:
            writer.release()

        logger.info(f"Video processing complete: {processed_count} frames processed")

        results = {
            "video_path": str(video_path),
            "total_frames": total_frames,
            "processed_frames": processed_count,
            "fps": fps,
            "frame_results": frame_results,
            "output_video": str(output_video) if output_video else None,
        }

        return results

    def _save_results(
        self,
        image_path: Union[str, Path],
        image: np.ndarray,
        results: Dict[str, Any],
    ):
        """
        Save detection results and annotated image.

        Args:
            image_path: Original image path
            image: Image array
            results: Detection results
        """
        image_path = Path(image_path)
        base_name = image_path.stem

        # Save annotated image
        if self.output_config.get("save_images", True):
            annotated = self.detector.annotate_image(
                image,
                results["detections"],
                draw_boxes=self.output_config.get("draw_boxes", True),
                draw_labels=self.output_config.get("draw_labels", True),
                draw_confidence=self.output_config.get("draw_confidence", True),
            )

            output_image_path = self.output_dir / f"{base_name}_detected.jpg"
            save_image(annotated, output_image_path)
            logger.info(f"Saved annotated image: {output_image_path}")

        # Save JSON results
        if self.output_config.get("save_json", True):
            output_json_path = self.output_dir / f"{base_name}_results.json"

            # Convert numpy types to native Python types for JSON serialization
            json_results = self._make_json_serializable(results)

            with open(output_json_path, "w") as f:
                json.dump(json_results, f, indent=2)

            logger.info(f"Saved results: {output_json_path}")

    def _make_json_serializable(self, obj):
        """
        Convert numpy types to native Python types for JSON serialization.

        Args:
            obj: Object to convert

        Returns:
            JSON-serializable object
        """
        if isinstance(obj, dict):
            return {key: self._make_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    def add_construction_zone(
        self,
        name: str,
        latitude: float,
        longitude: float,
        radius_km: float = 1.0,
    ):
        """
        Add a known construction zone for spatial context.

        Args:
            name: Zone name
            latitude: Zone latitude
            longitude: Zone longitude
            radius_km: Zone radius in kilometers
        """
        self.context_manager.add_construction_zone(name, latitude, longitude, radius_km)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get pipeline statistics.

        Returns:
            Statistics dictionary
        """
        return {
            "model_info": self.detector.get_model_info(),
            "context_stats": self.context_manager.get_stats(),
            "config": self.config,
        }
