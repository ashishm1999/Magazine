#!/usr/bin/env python3
"""
Example usage of the YOLO Road Work Detection Pipeline
Demonstrates various features and capabilities.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import RoadWorkDetectionPipeline
from src.utils.visualization import create_detection_summary
from datetime import datetime


def example_single_image():
    """Example: Process a single image"""
    print("=" * 60)
    print("Example 1: Single Image Detection")
    print("=" * 60)

    # Initialize pipeline
    pipeline = RoadWorkDetectionPipeline()

    # Process image (replace with actual image path)
    # results = pipeline.process_image(
    #     image_path="data/input/sample.jpg",
    #     latitude=37.7749,
    #     longitude=-122.4194,
    # )

    # print(create_detection_summary(results['detections'], include_context=True))
    print("Note: Add an image to data/input/ and uncomment the code above\n")


def example_with_construction_zones():
    """Example: Adding construction zones for spatial context"""
    print("=" * 60)
    print("Example 2: Construction Zones")
    print("=" * 60)

    pipeline = RoadWorkDetectionPipeline()

    # Add known construction zones
    pipeline.add_construction_zone(
        name="Downtown Bridge Project",
        latitude=37.7749,
        longitude=-122.4194,
        radius_km=2.0,
    )

    pipeline.add_construction_zone(
        name="Highway 101 Expansion",
        latitude=37.8,
        longitude=-122.4,
        radius_km=5.0,
    )

    # Get context statistics
    stats = pipeline.get_stats()
    print(f"Added {stats['context_stats'].get('construction_zones', 0)} zones")
    print("Spatial context will boost detections near these zones\n")


def example_temporal_context():
    """Example: How temporal context affects detections"""
    print("=" * 60)
    print("Example 3: Temporal Context")
    print("=" * 60)

    pipeline = RoadWorkDetectionPipeline()

    # Simulate detections at different times
    from src.context import TemporalContext

    temporal = TemporalContext()

    # Morning work hours
    morning = datetime(2024, 1, 15, 8, 0)  # Monday 8 AM
    context = temporal.get_context(morning)
    print(f"Morning (8 AM Monday): Confidence modifier = {context['confidence_modifier']:.2f}")

    # Night time
    night = datetime(2024, 1, 15, 23, 0)  # Monday 11 PM
    context = temporal.get_context(night)
    print(f"Night (11 PM Monday): Confidence modifier = {context['confidence_modifier']:.2f}")

    # Weekend
    weekend = datetime(2024, 1, 20, 14, 0)  # Saturday 2 PM
    context = temporal.get_context(weekend)
    print(f"Weekend (2 PM Saturday): Confidence modifier = {context['confidence_modifier']:.2f}")
    print()


def example_batch_processing():
    """Example: Batch processing multiple images"""
    print("=" * 60)
    print("Example 4: Batch Processing")
    print("=" * 60)

    pipeline = RoadWorkDetectionPipeline()

    # Process multiple images
    image_paths = [
        "data/input/image1.jpg",
        "data/input/image2.jpg",
        "data/input/image3.jpg",
    ]

    # Note: Uncomment when you have actual images
    # results = pipeline.process_batch(image_paths)
    #
    # print(f"Processed {len(results)} images")
    # total_detections = sum(r['num_detections'] for r in results)
    # print(f"Total detections: {total_detections}")

    print("Note: Add images to data/input/ and uncomment the code above\n")


def example_custom_config():
    """Example: Using custom configuration"""
    print("=" * 60)
    print("Example 5: Custom Configuration")
    print("=" * 60)

    # Custom config dictionary
    custom_config = {
        "model": {
            "type": "yolov8n",
            "confidence_threshold": 0.3,
            "device": "cpu",
        },
        "context": {
            "enabled": True,
            "temporal": {"enabled": True},
            "spatial": {"enabled": False},  # Disable spatial context
            "environmental": {"enabled": True},
            "historical": {"enabled": True},
        },
        "output": {
            "save_images": True,
            "save_json": True,
            "output_dir": "custom_output",
        },
    }

    pipeline = RoadWorkDetectionPipeline(config=custom_config)
    print("Pipeline initialized with custom config")
    print(f"Context providers enabled:")

    stats = pipeline.get_stats()
    for provider, enabled in stats['context_stats']['providers'].items():
        print(f"  - {provider}: {enabled}")
    print()


def example_context_analysis():
    """Example: Analyzing context information"""
    print("=" * 60)
    print("Example 6: Context Analysis")
    print("=" * 60)

    pipeline = RoadWorkDetectionPipeline()

    # Add a construction zone
    pipeline.add_construction_zone(
        name="Test Zone",
        latitude=37.7749,
        longitude=-122.4194,
        radius_km=1.0,
    )

    # Get full context for a location
    context = pipeline.context_manager.get_full_context(
        timestamp=datetime(2024, 1, 15, 9, 0),  # Monday 9 AM
        latitude=37.7749,
        longitude=-122.4194,
    )

    print("Full context information:")
    print(f"Temporal: {context['temporal']['time_period']}, "
          f"modifier={context['temporal']['confidence_modifier']:.2f}")
    print(f"Spatial: In construction zone = {context['spatial']['in_construction_zone']}, "
          f"modifier={context['spatial']['confidence_modifier']:.2f}")
    print()


def main():
    """Run all examples"""
    print("\n")
    print("*" * 60)
    print("YOLO Road Work Detection - Usage Examples")
    print("*" * 60)
    print()

    try:
        example_single_image()
        example_with_construction_zones()
        example_temporal_context()
        example_batch_processing()
        example_custom_config()
        example_context_analysis()

        print("=" * 60)
        print("Examples Complete!")
        print("=" * 60)
        print("\nFor more information, see README.md")

    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
