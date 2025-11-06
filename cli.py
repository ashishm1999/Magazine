#!/usr/bin/env python3
"""
Command Line Interface for YOLO Road Work Detection
"""

import click
import logging
from pathlib import Path
from datetime import datetime
import json

from src.pipeline import RoadWorkDetectionPipeline
from src.utils.visualization import create_detection_summary


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@click.group()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    help="Path to configuration file",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.pass_context
def cli(ctx, config, verbose):
    """YOLO Road Work Detection with Context Injection"""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    ctx.ensure_object(dict)
    ctx.obj["config"] = config


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--latitude", "-lat", type=float, help="Image location latitude")
@click.option("--longitude", "-lon", type=float, help="Image location longitude")
@click.option("--no-save", is_flag=True, help="Don't save output files")
@click.option("--show-context", is_flag=True, help="Show context information")
@click.pass_context
def detect(ctx, image_path, latitude, longitude, no_save, show_context):
    """Detect road work in a single image"""
    logger.info(f"Detecting road work in: {image_path}")

    # Initialize pipeline
    pipeline = RoadWorkDetectionPipeline(config=ctx.obj.get("config"))

    # Process image
    results = pipeline.process_image(
        image_path=image_path,
        latitude=latitude,
        longitude=longitude,
        save_output=not no_save,
    )

    # Check for errors
    if "error" in results:
        click.echo(f"Error: {results['error']}", err=True)
        return

    # Display results
    click.echo("\n" + "=" * 60)
    click.echo("DETECTION RESULTS")
    click.echo("=" * 60)

    summary = create_detection_summary(
        results["detections"],
        include_context=show_context,
    )
    click.echo(summary)

    if show_context and "context" in results:
        click.echo("=" * 60)
        click.echo("CONTEXT INFORMATION")
        click.echo("=" * 60)
        click.echo(json.dumps(results["context"], indent=2))

    if not no_save:
        click.echo("=" * 60)
        click.echo(f"Results saved to: {pipeline.output_dir}")


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True))
@click.option("--pattern", "-p", default="*.jpg", help="File pattern (e.g., *.jpg)")
@click.option("--no-save", is_flag=True, help="Don't save output files")
@click.pass_context
def batch(ctx, input_dir, pattern, no_save):
    """Process a batch of images"""
    input_dir = Path(input_dir)
    image_paths = list(input_dir.glob(pattern))

    if not image_paths:
        click.echo(f"No images found matching pattern: {pattern}", err=True)
        return

    logger.info(f"Found {len(image_paths)} images to process")

    # Initialize pipeline
    pipeline = RoadWorkDetectionPipeline(config=ctx.obj.get("config"))

    # Process batch
    results = pipeline.process_batch(
        image_paths=image_paths,
        save_output=not no_save,
    )

    # Display summary
    click.echo("\n" + "=" * 60)
    click.echo("BATCH PROCESSING RESULTS")
    click.echo("=" * 60)

    total_detections = sum(r.get("num_detections", 0) for r in results)
    click.echo(f"Processed: {len(results)} images")
    click.echo(f"Total detections: {total_detections}")

    # Show per-image summary
    for i, (path, result) in enumerate(zip(image_paths, results), 1):
        click.echo(f"\n{i}. {path.name}: {result.get('num_detections', 0)} detections")

    if not no_save:
        click.echo("\n" + "=" * 60)
        click.echo(f"Results saved to: {pipeline.output_dir}")


@cli.command()
@click.argument("video_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output video path")
@click.option("--frame-skip", "-fs", default=1, help="Process every Nth frame")
@click.option("--max-frames", "-mf", default=0, help="Maximum frames to process")
@click.pass_context
def video(ctx, video_path, output, frame_skip, max_frames):
    """Process a video for road work detection"""
    logger.info(f"Processing video: {video_path}")

    # Initialize pipeline
    pipeline = RoadWorkDetectionPipeline(config=ctx.obj.get("config"))

    # Process video
    results = pipeline.process_video(
        video_path=video_path,
        output_video=output,
        frame_skip=frame_skip,
        max_frames=max_frames,
    )

    # Check for errors
    if "error" in results:
        click.echo(f"Error: {results['error']}", err=True)
        return

    # Display results
    click.echo("\n" + "=" * 60)
    click.echo("VIDEO PROCESSING RESULTS")
    click.echo("=" * 60)
    click.echo(f"Total frames: {results['total_frames']}")
    click.echo(f"Processed frames: {results['processed_frames']}")

    total_detections = sum(
        f.get("num_detections", 0) for f in results["frame_results"]
    )
    click.echo(f"Total detections: {total_detections}")

    if output:
        click.echo(f"\nOutput video saved to: {output}")


@cli.command()
@click.option("--name", "-n", required=True, help="Zone name")
@click.option("--latitude", "-lat", required=True, type=float, help="Zone latitude")
@click.option("--longitude", "-lon", required=True, type=float, help="Zone longitude")
@click.option("--radius", "-r", default=1.0, type=float, help="Zone radius in km")
@click.pass_context
def add_zone(ctx, name, latitude, longitude, radius):
    """Add a construction zone for spatial context"""
    # This would typically save to a persistent database
    # For now, we'll just display the information
    click.echo("Construction zone added:")
    click.echo(f"  Name: {name}")
    click.echo(f"  Location: ({latitude}, {longitude})")
    click.echo(f"  Radius: {radius} km")
    click.echo("\nNote: To persist zones, add them to config/config.yaml")


@cli.command()
@click.pass_context
def info(ctx):
    """Show pipeline information and statistics"""
    pipeline = RoadWorkDetectionPipeline(config=ctx.obj.get("config"))
    stats = pipeline.get_stats()

    click.echo("\n" + "=" * 60)
    click.echo("PIPELINE INFORMATION")
    click.echo("=" * 60)

    # Model info
    model_info = stats["model_info"]
    click.echo("\nModel:")
    click.echo(f"  Type: {model_info['model_type']}")
    click.echo(f"  Device: {model_info['device']}")
    click.echo(f"  Classes: {model_info['num_classes']}")
    click.echo(f"  Confidence threshold: {model_info['confidence_threshold']}")

    # Context info
    context_stats = stats["context_stats"]
    click.echo("\nContext:")
    click.echo(f"  Enabled: {context_stats['enabled']}")
    click.echo("  Providers:")
    for provider, enabled in context_stats["providers"].items():
        click.echo(f"    - {provider}: {'✓' if enabled else '✗'}")

    if "historical_stats" in context_stats:
        hist = context_stats["historical_stats"]
        click.echo(f"\nHistorical detections: {hist['total_detections']}")


if __name__ == "__main__":
    cli(obj={})
