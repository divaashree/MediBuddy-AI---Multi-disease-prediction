import requests
import json

# Test data for a sample patient
test_data = {
    "pregnancies": 2,
    "glucose": 120,
    "blood_pressure": 70,
    "skin_thickness": 20,
    "insulin": 80,
    "bmi": 25.5,
    "diabetes_pedigree": 0.3,
    "age": 35
}

print("🧪 Testing Diabetes Prediction API...")
print("=" * 50)

# Test health endpoint first
try:
    print("1. Testing health endpoint...")
    health_response = requests.get('http://127.0.0.1:5000/health')
    print(f"   ✅ Health Status: {health_response.status_code}")
    if health_response.status_code == 200:
        print(f"   📊 Health Response: {health_response.json()}")
    print()
except Exception as e:
    print(f"   ❌ Health check failed: {e}")
    print()

# Test prediction endpoint
try:
    print("2. Testing prediction endpoint...")
    print(f"   📋 Test Data: {test_data}")
    response = requests.post('http://127.0.0.1:5000/predict', json=test_data)
    print(f"   ✅ Prediction Status: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"   🎯 Prediction Result:")
        print(f"      - Probability: {result.get('probability', 'N/A'):.4f}")
        print(f"      - Prediction: {result.get('prediction', 'N/A')}")
        print(f"      - Risk Level: {result.get('risk_level', 'N/A')}")
    else:
        print(f"   ❌ Error: {response.json()}")
        
except Exception as e:
    print(f"   ❌ Prediction failed: {e}")

print("=" * 50)