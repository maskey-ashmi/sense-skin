#!/usr/bin/env python3
"""
Test full predict flow
"""
from pathlib import Path
from routes.prediction_routes import (
    get_enhanced_basic_routine,
    get_enhanced_active_routine,
)
from ensemble_web_integration import predict_acne_from_image

PROJECT_ROOT = Path(__file__).parent

def main():
    test_image = PROJECT_ROOT / ".gitignore" / "custom_test" / "acne-face.webp"
    
    print(f"Testing predict_acne_from_image...")
    result = predict_acne_from_image(str(test_image))
    print(f"✅ predict_acne_from_image returned:")
    print(f"  - severity: {result.get('severity')}")
    print(f"  - count: {result.get('count')}")
    print(f"  - confidence: {result.get('confidence')}")
    
    print(f"\nTesting get_enhanced_basic_routine...")
    basic = get_enhanced_basic_routine(25, "oily", result.get("severity"), {})
    print(f"✅ basic routine: {basic}")
    
    print(f"\nTesting get_enhanced_active_routine...")
    advanced = get_enhanced_active_routine(25, "oily", result.get("severity"), {})
    print(f"✅ advanced routine: {advanced}")
    
    print("\n✅ All functions work!")

if __name__ == "__main__":
    main()
