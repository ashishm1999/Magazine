# YOLO Road Work Detection with Context Injection

A comprehensive application for detecting road work using YOLO (You Only Look Once) object detection enhanced with contextual information injection. The system uses temporal, spatial, environmental, and historical context to improve detection accuracy and relevance.

## Features

### 🎯 Core Detection
- **YOLO Integration**: Powered by YOLOv8 for fast and accurate object detection
- **Multiple Interfaces**: CLI, Python API, and REST API (FastAPI)
- **Batch Processing**: Process single images, batches, or entire videos
- **Customizable Models**: Support for custom trained YOLO models

### 🧠 Context Injection System

The unique feature of this application is the context injection system that enhances detections:

1. **Temporal Context**
   - Time-of-day awareness (road work more likely during business hours)
   - Day-of-week consideration (weekdays vs weekends)
   - Confidence adjustment based on temporal patterns

2. **Spatial Context**
   - Known construction zone tracking
   - Location-based confidence boosting
   - Geographic pattern recognition

3. **Environmental Context**
   - Lighting condition analysis
   - Weather integration (optional, with API key)
   - Image quality assessment

4. **Historical Context**
   - Detection pattern tracking
   - Repeated detection confidence boost
   - Historical trend analysis

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA for GPU acceleration

### Setup

1. **Clone the repository**
```bash
git clone <repository-url>
cd Magazine
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download YOLO model** (first run will auto-download)
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

## Quick Start

### Command Line Interface (CLI)

**Detect road work in a single image:**
```bash
python cli.py detect path/to/image.jpg
```

**With location context:**
```bash
python cli.py detect image.jpg --latitude 37.7749 --longitude -122.4194
```

**Batch processing:**
```bash
python cli.py batch path/to/images/ --pattern "*.jpg"
```

**Video processing:**
```bash
python cli.py video path/to/video.mp4 --output output.mp4
```

**Show pipeline information:**
```bash
python cli.py info
```

### Web API

**Start the API server:**
```bash
python app.py
# or
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

**API Endpoints:**
- `GET /` - API information
- `GET /health` - Health check
- `GET /stats` - Pipeline statistics
- `POST /detect` - Detect road work in uploaded image
- `POST /add-zone` - Add construction zone
- `GET /zones` - List construction zones
- `GET /output/{filename}` - Retrieve output files

**Example API usage with curl:**
```bash
# Upload and detect
curl -X POST "http://localhost:8000/detect" \
  -F "file=@image.jpg" \
  -F "latitude=37.7749" \
  -F "longitude=-122.4194"

# Get statistics
curl http://localhost:8000/stats

# Add construction zone
curl -X POST "http://localhost:8000/add-zone" \
  -F "name=Downtown Construction" \
  -F "latitude=37.7749" \
  -F "longitude=-122.4194" \
  -F "radius_km=1.5"
```

### Python API

```python
from src.pipeline import RoadWorkDetectionPipeline
from datetime import datetime

# Initialize pipeline
pipeline = RoadWorkDetectionPipeline()

# Process a single image
results = pipeline.process_image(
    image_path="path/to/image.jpg",
    latitude=37.7749,
    longitude=-122.4194,
    timestamp=datetime.now()
)

# Access results
print(f"Found {results['num_detections']} detections")
for detection in results['detections']:
    print(f"- {detection['class_name']}: {detection['confidence']:.2f}")

# Add construction zones
pipeline.add_construction_zone(
    name="Highway 101 Construction",
    latitude=37.7749,
    longitude=-122.4194,
    radius_km=2.0
)

# Process batch
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]
batch_results = pipeline.process_batch(image_paths)

# Process video
video_results = pipeline.process_video(
    video_path="dashcam.mp4",
    output_video="output.mp4",
    frame_skip=2  # Process every other frame
)
```

## Configuration

Edit `config/config.yaml` to customize the application:

```yaml
model:
  type: "yolov8n"  # Model size: n (nano), s (small), m (medium), l (large), x (xlarge)
  confidence_threshold: 0.25
  device: "cpu"  # or "cuda" for GPU

detection:
  target_classes:
    - "person"
    - "truck"
    - "car"
    - "traffic light"

context:
  enabled: true
  temporal:
    enabled: true
    high_probability_hours:
      - [6, 10]   # Morning
      - [14, 18]  # Afternoon

  spatial:
    enabled: true
    construction_zones:
      - name: "Downtown Project"
        lat: 37.7749
        lon: -122.4194
        radius_km: 1.0

  environmental:
    enabled: true
    low_light_threshold: 50

  historical:
    enabled: true
    memory_size: 100

output:
  save_images: true
  save_json: true
  output_dir: "data/output"
```

## Project Structure

```
Magazine/
├── config/
│   └── config.yaml          # Configuration file
├── src/
│   ├── __init__.py
│   ├── pipeline.py          # Main detection pipeline
│   ├── detector/
│   │   ├── __init__.py
│   │   └── yolo_detector.py # YOLO wrapper
│   ├── context/
│   │   ├── __init__.py
│   │   ├── context_manager.py
│   │   ├── temporal_context.py
│   │   ├── spatial_context.py
│   │   ├── environmental_context.py
│   │   └── historical_context.py
│   └── utils/
│       ├── __init__.py
│       ├── config_loader.py
│       ├── image_utils.py
│       └── visualization.py
├── data/
│   ├── input/              # Place input images here
│   └── output/             # Output files saved here
├── models/                 # YOLO model weights
├── tests/                  # Test files
├── cli.py                  # Command line interface
├── app.py                  # FastAPI web application
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## How Context Injection Works

Context injection enhances raw YOLO detections by considering additional information:

1. **Raw Detection**: YOLO detects objects with base confidence scores
2. **Context Analysis**: Multiple context providers analyze:
   - Current time → Is it typical work hours?
   - Location → Is it near a construction zone?
   - Image quality → Are lighting conditions good?
   - History → Have we seen similar detections before?
3. **Confidence Adjustment**: Context modifiers adjust detection confidence
4. **Final Output**: Enhanced detections with context-aware confidence scores

**Example:**
```
Raw detection: "truck" at 65% confidence
+ Temporal context: 8 AM on Tuesday → +20% (work hours)
+ Spatial context: In known construction zone → +30%
+ Environmental: Good lighting → 0%
+ Historical: Similar truck detected here before → +10%
= Final confidence: min(100%, 65% * 1.2 * 1.3 * 1.1) = 94%
```

## Advanced Usage

### Custom YOLO Models

Train your own YOLO model on road work-specific data:

```python
from ultralytics import YOLO

# Train custom model
model = YOLO('yolov8n.pt')
model.train(data='roadwork.yaml', epochs=100)

# Use in pipeline
pipeline = RoadWorkDetectionPipeline()
pipeline.config['model']['custom_weights'] = 'path/to/best.pt'
```

### Extending Context Providers

Create custom context providers:

```python
from src.context.context_manager import ContextManager

class CustomContext:
    def get_context(self, **kwargs):
        # Your logic here
        return {"confidence_modifier": 1.1}

    def apply_context(self, detections, **kwargs):
        context = self.get_context(**kwargs)
        # Modify detections
        return detections

# Add to pipeline
pipeline = RoadWorkDetectionPipeline()
pipeline.context_manager.custom = CustomContext()
```

## Performance Tips

1. **GPU Acceleration**: Set `device: "cuda"` in config if you have a GPU
2. **Model Size**: Use smaller models (yolov8n) for speed, larger (yolov8x) for accuracy
3. **Video Processing**: Use `frame_skip` to process fewer frames
4. **Batch Processing**: Process multiple images together for efficiency
5. **Context Providers**: Disable unused context providers for faster processing

## Troubleshooting

**Issue: Model download fails**
- Manually download from [Ultralytics GitHub](https://github.com/ultralytics/assets/releases)
- Place in `models/` directory

**Issue: Low detection accuracy**
- Increase confidence threshold in config
- Use a larger model (yolov8m, yolov8l, yolov8x)
- Train custom model on road work data

**Issue: Slow processing**
- Reduce image size in config
- Use GPU acceleration
- Use smaller model (yolov8n)
- Disable context providers

**Issue: Out of memory**
- Reduce batch size
- Use smaller model
- Reduce image size

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - See LICENSE file for details

## Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for the object detection model
- [FastAPI](https://fastapi.tiangolo.com/) for the web framework
- [OpenCV](https://opencv.org/) for image processing

## Citation

If you use this project in your research, please cite:

```bibtex
@software{yolo_roadwork_detection,
  title={YOLO Road Work Detection with Context Injection},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/Magazine}
}
```

## Contact

For questions or support, please open an issue on GitHub.
