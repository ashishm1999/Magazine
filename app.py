#!/usr/bin/env python3
"""
FastAPI Web Application for YOLO Road Work Detection
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import tempfile
import shutil
from typing import Optional
import uvicorn

from src.pipeline import RoadWorkDetectionPipeline
from src.utils.image_utils import load_image, save_image


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Initialize FastAPI app
app = FastAPI(
    title="YOLO Road Work Detection API",
    description="API for detecting road work using YOLO with context injection",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize pipeline
pipeline = None


@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup"""
    global pipeline
    logger.info("Initializing detection pipeline...")
    pipeline = RoadWorkDetectionPipeline()
    logger.info("Pipeline initialized successfully")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "YOLO Road Work Detection API",
        "version": "1.0.0",
        "endpoints": {
            "detect": "/detect - Detect road work in an image",
            "detect_url": "/detect-url - Detect from image URL",
            "stats": "/stats - Get pipeline statistics",
            "health": "/health - Health check",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "pipeline_initialized": pipeline is not None,
    }


@app.get("/stats")
async def get_stats():
    """Get pipeline statistics"""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    stats = pipeline.get_stats()
    return stats


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    return_image: bool = Form(False),
):
    """
    Detect road work in an uploaded image.

    Args:
        file: Image file to process
        latitude: Image location latitude (optional)
        longitude: Image location longitude (optional)
        return_image: Return annotated image (default: False)

    Returns:
        Detection results and optionally annotated image
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp_file:
        shutil.copyfileobj(file.file, tmp_file)
        tmp_path = tmp_file.name

    try:
        # Process image
        logger.info(f"Processing uploaded image: {file.filename}")
        results = pipeline.process_image(
            image_path=tmp_path,
            latitude=latitude,
            longitude=longitude,
            save_output=True,
        )

        # Check for errors
        if "error" in results:
            raise HTTPException(status_code=500, detail=results["error"])

        # Prepare response
        response = {
            "filename": file.filename,
            "num_detections": results["num_detections"],
            "detections": results["detections"],
        }

        # Include context if available
        if "context" in results:
            response["context"] = results["context"]

        # Return annotated image if requested
        if return_image:
            # Find the saved annotated image
            image_name = Path(tmp_path).stem
            annotated_path = pipeline.output_dir / f"{image_name}_detected.jpg"

            if annotated_path.exists():
                response["annotated_image_url"] = f"/output/{annotated_path.name}"

        return JSONResponse(content=response)

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Cleanup temporary file
        Path(tmp_path).unlink(missing_ok=True)


@app.get("/output/{filename}")
async def get_output_file(filename: str):
    """
    Retrieve an output file (annotated image or results).

    Args:
        filename: Name of the output file

    Returns:
        The requested file
    """
    file_path = pipeline.output_dir / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    # Check file extension to determine media type
    if file_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
        media_type = "image/jpeg"
    elif file_path.suffix.lower() == ".json":
        media_type = "application/json"
    else:
        media_type = "application/octet-stream"

    return FileResponse(file_path, media_type=media_type)


@app.post("/add-zone")
async def add_construction_zone(
    name: str = Form(...),
    latitude: float = Form(...),
    longitude: float = Form(...),
    radius_km: float = Form(1.0),
):
    """
    Add a construction zone for spatial context.

    Args:
        name: Zone name
        latitude: Zone latitude
        longitude: Zone longitude
        radius_km: Zone radius in kilometers

    Returns:
        Confirmation message
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        pipeline.add_construction_zone(name, latitude, longitude, radius_km)
        return {
            "message": "Construction zone added successfully",
            "zone": {
                "name": name,
                "latitude": latitude,
                "longitude": longitude,
                "radius_km": radius_km,
            },
        }
    except Exception as e:
        logger.error(f"Error adding construction zone: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/zones")
async def get_construction_zones():
    """
    Get all construction zones.

    Returns:
        List of construction zones
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    zones = pipeline.context_manager.spatial.get_zones() if pipeline.context_manager.spatial else []
    return {"zones": zones}


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
