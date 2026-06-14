#!/usr/bin/env python3
"""
Test JSON response generation
"""
from pathlib import Path
from flask import json
from ensemble_web_integration import predict_acne_from_image

PROJECT_ROOT = Path(__file__).parent

def main():
    test_image = PROJECT_ROOT / ".gitignore" / "custom_test" / "acne-face.webp"
    
    print(f"Testing predict_acne_from_image...")
    result = predict_acne_from_image(str(test_image))
    
    print(f"\nTesting JSON serialization...")
    try:
        json_data = json.dumps(result)
        print("✅ JSON serialization passed!")
        print(f"  Keys in result: {list(result.keys())}")
        print(f"  Detections: {len(result.get('detections', []))}")
        if result.get('detections'):
            print(f"  First detection: {result['detections'][0]}")
            print(f"  First detection bbox type: {[type(x) for x in result['detections'][0]['bbox']]}")
    except Exception as e:
        print(f"❌ JSON serialization failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
