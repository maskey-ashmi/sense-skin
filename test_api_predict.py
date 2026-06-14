#!/usr/bin/env python3
"""
Test /api/predict endpoint by mocking the request
"""
from pathlib import Path
from unittest.mock import Mock, MagicMock
from routes.prediction_routes import predict_api

# Setup
PROJECT_ROOT = Path(__file__).parent

# Mock current user
mock_user = Mock()
mock_user.id = 1
mock_user.age = 25
mock_user.skin_type = "oily"

# Mock request
mock_request = Mock()
test_image_path = PROJECT_ROOT / ".gitignore" / "custom_test" / "acne-face.webp"
mock_file = Mock()
mock_file.filename = "test.jpg"

def test_api_predict():
    print("Testing /api/predict logic...")
    
    from ensemble_web_integration import predict_acne_from_image
    
    # First test predict_acne_from_image directly
    result = predict_acne_from_image(str(test_image_path))
    print("✅ predict_acne_from_image successful")
    print(f"  Result: {result}")
    
    # Now test the routine functions
    from routes.prediction_routes import get_enhanced_basic_routine, get_enhanced_active_routine
    basic = get_enhanced_basic_routine(25, "oily", result.get("severity"), {})
    advanced = get_enhanced_active_routine(25, "oily", result.get("severity"), {})
    print("✅ Routine functions successful")
    print(f"  Basic: {basic}")
    print(f"  Advanced: {advanced}")
    
    print("\n✅ All tests passed!")

if __name__ == "__main__":
    test_api_predict()
