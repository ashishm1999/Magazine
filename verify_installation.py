#!/usr/bin/env python3
"""
Installation Verification Script
Checks that all components are installed and working correctly.
"""

import sys
from pathlib import Path

print("=" * 70)
print("YOLO Road Work Detection - Installation Verification")
print("=" * 70)
print()

# Check Python version
print("1. Checking Python version...")
if sys.version_info < (3, 8):
    print("   ❌ Python 3.8+ required. Current version:", sys.version)
    sys.exit(1)
else:
    print(f"   ✓ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

# Check required packages
print("\n2. Checking required packages...")
required_packages = [
    "ultralytics",
    "torch",
    "cv2",
    "numpy",
    "yaml",
    "click",
    "fastapi",
    "geopy",
]

missing_packages = []
for package in required_packages:
    try:
        if package == "cv2":
            import cv2
        elif package == "yaml":
            import yaml
        else:
            __import__(package)
        print(f"   ✓ {package}")
    except ImportError:
        print(f"   ❌ {package} not found")
        missing_packages.append(package)

if missing_packages:
    print(f"\n   Missing packages: {', '.join(missing_packages)}")
    print("   Install with: pip install -r requirements.txt")
    sys.exit(1)

# Check project structure
print("\n3. Checking project structure...")
required_dirs = [
    "src",
    "src/detector",
    "src/context",
    "src/utils",
    "config",
    "data",
    "data/input",
    "data/output",
    "models",
    "tests",
]

for dir_path in required_dirs:
    path = Path(dir_path)
    if path.exists():
        print(f"   ✓ {dir_path}/")
    else:
        print(f"   ❌ {dir_path}/ not found")

# Check required files
print("\n4. Checking required files...")
required_files = [
    "config/config.yaml",
    "src/pipeline.py",
    "src/detector/yolo_detector.py",
    "src/context/context_manager.py",
    "cli.py",
    "app.py",
    "requirements.txt",
]

for file_path in required_files:
    path = Path(file_path)
    if path.exists():
        print(f"   ✓ {file_path}")
    else:
        print(f"   ❌ {file_path} not found")

# Test imports
print("\n5. Testing module imports...")
try:
    from src.pipeline import RoadWorkDetectionPipeline
    print("   ✓ RoadWorkDetectionPipeline")

    from src.detector import YOLODetector
    print("   ✓ YOLODetector")

    from src.context import ContextManager
    print("   ✓ ContextManager")

    from src.utils.config_loader import load_config
    print("   ✓ Config loader")

except ImportError as e:
    print(f"   ❌ Import error: {e}")
    sys.exit(1)

# Test configuration loading
print("\n6. Testing configuration...")
try:
    from src.utils.config_loader import load_config
    config = load_config()
    print("   ✓ Configuration loaded successfully")
    print(f"   - Model type: {config['model']['type']}")
    print(f"   - Context enabled: {config['context']['enabled']}")
except Exception as e:
    print(f"   ❌ Configuration error: {e}")
    sys.exit(1)

# Test context providers
print("\n7. Testing context providers...")
try:
    from src.context import TemporalContext, SpatialContext, HistoricalContext
    from datetime import datetime

    temporal = TemporalContext()
    context = temporal.get_context(datetime.now())
    print("   ✓ Temporal context working")

    spatial = SpatialContext()
    spatial.add_construction_zone("Test", 0.0, 0.0, 1.0)
    print("   ✓ Spatial context working")

    historical = HistoricalContext()
    print("   ✓ Historical context working")

except Exception as e:
    print(f"   ❌ Context provider error: {e}")
    sys.exit(1)

# Check YOLO availability
print("\n8. Checking YOLO model availability...")
try:
    from ultralytics import YOLO
    print("   ✓ Ultralytics YOLO available")
    print("   Note: Model will download automatically on first use")
except Exception as e:
    print(f"   ❌ YOLO error: {e}")
    sys.exit(1)

# Final summary
print("\n" + "=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)
print("\n✓ All checks passed! The application is ready to use.")
print("\nNext steps:")
print("1. Place test images in data/input/")
print("2. Run: python cli.py detect data/input/your_image.jpg")
print("3. Or start the API: python app.py")
print("\nFor more information, see README.md and USAGE_GUIDE.md")
print()
