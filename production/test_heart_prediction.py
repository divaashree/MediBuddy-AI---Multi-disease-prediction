import requests
import json

# Test data for a sample patient (heart disease)
test_data = {
    "age": 52,
    "sex": 1,  # 1 = male, 0 = female
    "cp": 0,   # chest pain type
    "trestbps": 125,  # resting blood pressure
    "chol": 212,      # cholesterol
    "fbs": 0,         # fasting blood sugar
    "restecg": 1,     # resting electrocardiographic results
    "thalach": 168,   # maximum heart rate achieved
    "exang": 0,       # exercise induced angina
    "oldpeak": 1.0,   # ST depression induced by exercise
    "slope": 2,       # slope of the peak exercise ST segment
    "ca": 2,          # number of major vessels
    "thal": 3         # thalassemia
}

print("❤️ Testing Heart Disease Prediction API...")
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

# Test heart prediction endpoint
try:
    print("2. Testing heart disease prediction endpoint...")
    print(f"   📋 Test Data: {test_data}")
    response = requests.post('http://127.0.0.1:5000/predict/heart', json=test_data)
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
    print(f"   ❌ Heart prediction failed: {e}")

print("=" * 50)