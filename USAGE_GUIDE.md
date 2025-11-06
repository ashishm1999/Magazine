# Usage Guide: YOLO Road Work Detection

## Quick Start Guide

### 1. Installation

```bash
# Clone and enter directory
git clone <repository-url>
cd Magazine

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Test Installation

```bash
# Test basic functionality
python -c "from src.pipeline import RoadWorkDetectionPipeline; print('Installation successful!')"

# Run example code
python examples/example_usage.py

# Run tests
pytest tests/test_basic.py -v
```

### 3. First Detection

Place a test image in `data/input/` and run:

```bash
python cli.py detect data/input/your_image.jpg
```

## Understanding Context Injection

### What is Context Injection?

Context injection enhances raw YOLO detections by incorporating additional information:

```
Raw YOLO Detection + Context = Enhanced Detection
      (70%)          (+15%)        (85%)
```

### Context Types

#### 1. Temporal Context
**What**: Adjusts confidence based on time of day and day of week

**Why**: Road work typically occurs during business hours on weekdays

**Example**:
```python
# Detection at 8 AM Monday: +20% confidence
# Detection at 11 PM Saturday: -20% confidence
```

**Configure**:
```yaml
context:
  temporal:
    enabled: true
    high_probability_hours:
      - [6, 10]   # Morning rush
      - [14, 18]  # Afternoon
    low_probability_hours:
      - [22, 6]   # Night
```

#### 2. Spatial Context
**What**: Boosts confidence near known construction zones

**Why**: Road work is more likely in areas with ongoing projects

**Example**:
```python
pipeline.add_construction_zone(
    name="Downtown Bridge Project",
    latitude=37.7749,
    longitude=-122.4194,
    radius_km=2.0
)
# Detections within 2km get +30% confidence
```

**Configure**:
```yaml
context:
  spatial:
    enabled: true
    construction_zones:
      - name: "Zone 1"
        lat: 37.7749
        lon: -122.4194
        radius_km: 1.0
```

#### 3. Environmental Context
**What**: Adjusts for lighting and weather conditions

**Why**: Poor conditions can affect detection quality

**Example**:
- Low light: -15% confidence
- Overexposed: -10% confidence
- Good lighting: 0% change

**Configure**:
```yaml
context:
  environmental:
    enabled: true
    low_light_threshold: 50  # 0-255
    weather_api_key: null    # Optional
```

#### 4. Historical Context
**What**: Tracks past detections and boosts repeated patterns

**Why**: Consistent detections indicate reliability

**Example**:
- First detection: 70% confidence
- Second detection (same location): 77% (+10%)
- Third detection: 84% (+10%)

**Configure**:
```yaml
context:
  historical:
    enabled: true
    memory_size: 100
    repeat_detection_boost: 0.1
```

## Common Use Cases

### Use Case 1: Traffic Camera Monitoring

Monitor a fixed traffic camera for road work:

```python
from src.pipeline import RoadWorkDetectionPipeline

# Initialize
pipeline = RoadWorkDetectionPipeline()

# Add known construction zones
pipeline.add_construction_zone(
    name="Highway 101 Construction",
    latitude=37.7749,
    longitude=-122.4194,
    radius_km=3.0
)

# Process camera feed
results = pipeline.process_image(
    image_path="camera_feed.jpg",
    latitude=37.7749,
    longitude=-122.4194
)

if results['num_detections'] > 0:
    print("⚠️  Road work detected!")
```

### Use Case 2: Dashcam Video Analysis

Analyze dashcam footage:

```python
results = pipeline.process_video(
    video_path="dashcam.mp4",
    output_video="analyzed.mp4",
    frame_skip=5  # Process every 5th frame for speed
)

# Find frames with most detections
top_frames = sorted(
    results['frame_results'],
    key=lambda x: x['num_detections'],
    reverse=True
)[:10]
```

### Use Case 3: Batch Image Analysis

Process multiple images from different locations:

```python
import pandas as pd

# Image metadata
images = [
    {"path": "img1.jpg", "lat": 37.7749, "lon": -122.4194},
    {"path": "img2.jpg", "lat": 37.8, "lon": -122.4},
    {"path": "img3.jpg", "lat": 37.75, "lon": -122.45},
]

# Process all
results = []
for img in images:
    result = pipeline.process_image(
        image_path=img["path"],
        latitude=img["lat"],
        longitude=img["lon"]
    )
    results.append({
        "path": img["path"],
        "detections": result['num_detections'],
        "location": (img["lat"], img["lon"])
    })

# Analyze
df = pd.DataFrame(results)
print(df.sort_values('detections', ascending=False))
```

### Use Case 4: Real-time API Service

Deploy as a web service:

```python
# Start server
python app.py

# In another terminal, test
curl -X POST "http://localhost:8000/detect" \
  -F "file=@test.jpg" \
  -F "latitude=37.7749" \
  -F "longitude=-122.4194"
```

## Performance Optimization

### For Speed
```yaml
model:
  type: "yolov8n"  # Fastest model
  img_size: 640    # Standard size
  device: "cuda"   # Use GPU if available

processing:
  frame_skip: 3    # For videos

context:
  enabled: false   # Disable if not needed
```

### For Accuracy
```yaml
model:
  type: "yolov8x"  # Largest model
  confidence_threshold: 0.2  # Lower threshold
  img_size: 1280   # Higher resolution

context:
  enabled: true    # Enable all context
```

### Balanced
```yaml
model:
  type: "yolov8m"  # Medium model
  confidence_threshold: 0.25
  device: "cuda"

context:
  enabled: true
  temporal:
    enabled: true
  spatial:
    enabled: true
  environmental:
    enabled: false  # Disable expensive checks
  historical:
    enabled: true
```

## Troubleshooting

### Problem: "Model not found"
**Solution**: Model downloads automatically on first run. If it fails:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

### Problem: "CUDA out of memory"
**Solution**: Reduce batch size or image size:
```yaml
model:
  img_size: 416  # Smaller size
processing:
  batch_size: 1
```

### Problem: "Too many false positives"
**Solution**: Increase confidence threshold:
```yaml
model:
  confidence_threshold: 0.4  # Higher = fewer detections
```

### Problem: "Missing detections"
**Solution**: Lower threshold or use larger model:
```yaml
model:
  type: "yolov8l"  # Larger model
  confidence_threshold: 0.15  # Lower threshold
```

## Advanced: Custom Training

Train YOLO on road work-specific dataset:

```python
from ultralytics import YOLO

# Prepare dataset in YOLO format
# See: https://docs.ultralytics.com/datasets/

# Train
model = YOLO('yolov8n.pt')
results = model.train(
    data='roadwork.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)

# Use in pipeline
pipeline = RoadWorkDetectionPipeline()
pipeline.config['model']['custom_weights'] = 'runs/detect/train/weights/best.pt'
```

## Tips and Best Practices

1. **Start Simple**: Begin with default config, then customize
2. **Use Context**: Context injection significantly improves accuracy
3. **Test Thoroughly**: Validate on diverse images before deployment
4. **Monitor Performance**: Track detection rates and false positives
5. **Update Zones**: Keep construction zones up-to-date
6. **Batch Process**: More efficient than individual images
7. **GPU Acceleration**: Essential for real-time video processing
8. **Log Everything**: Enable verbose logging for debugging

## Getting Help

- Check the main README.md for comprehensive documentation
- Run examples: `python examples/example_usage.py`
- View API docs: Visit `http://localhost:8000/docs` when server is running
- Report issues on GitHub

## Next Steps

1. ✅ Install and test the application
2. ✅ Process your first image
3. ✅ Configure context providers
4. ✅ Try batch processing
5. ✅ Deploy as API service
6. ✅ Train custom model (optional)
