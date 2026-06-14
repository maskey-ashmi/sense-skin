#!/usr/bin/env python3
"""
Test script for single-class acne detection
"""
from pathlib import Path
from ensemble_web_integration import predict_acne_from_image

PROJECT_ROOT = Path(__file__).parent

def main():
    # Use a test image from custom_test directory
    test_image = PROJECT_ROOT / ".gitignore" / "custom_test" / "acne-face.webp"
    
    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        test_image = PROJECT_ROOT / ".gitignore" / "custom_test" / "img2.jpg"
        if not test_image.exists():
            print("No test images found!")
            return

    print(f"Testing with image: {test_image}")
    result = predict_acne_from_image(str(test_image))
    print(f"\nPrediction result:")
    print(f"  Severity: {result.get('severity')}")
    print(f"  Count: {result.get('count')}")
    print(f"  Confidence: {result.get('confidence')}")
    print(f"  Detections: {len(result.get('detections', []))}")
    
    if result.get('detections'):
        print(f"\nFirst detection: {result['detections'][0]}")

if __name__ == "__main__":
    main()
