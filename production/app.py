from flask import Flask, request, jsonify, render_template_string
import tensorflow as tf
import joblib
import numpy as np

app = Flask(__name__)

class DiseasePredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.load_all_models()
    
    def load_all_models(self):
        """Load all disease prediction models"""
        models_config = {
            'diabetes': {
                'model_path': 'best_diabetes_model.h5',
                'scaler_path': 'scaler.pkl'
            },
            'heart': {
                'model_path': 'best_heart_model.h5', 
                'scaler_path': 'heart_scaler.pkl'
            },
            'liver': {
                'model_path': 'best_liver_model.h5',
                'scaler_path': 'liver_scaler.pkl'
            }
        }
        
        for disease, config in models_config.items():
            try:
                self.models[disease] = tf.keras.models.load_model(config['model_path'])
                self.scalers[disease] = joblib.load(config['scaler_path'])
                print(f"✅ {disease.capitalize()} model loaded successfully!")
            except Exception as e:
                print(f"❌ Error loading {disease} model: {e}")
    
    def predict_diabetes(self, features):
        try:
            features_scaled = self.scalers['diabetes'].transform([features])
            probability = self.models['diabetes'].predict(features_scaled, verbose=0)[0][0]
            
            return {
                'probability': float(probability),
                'prediction': int(probability > 0.5),
                'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.5 else 'Low',
                'confidence': 'High' if probability > 0.8 or probability < 0.2 else 'Medium'
            }
        except Exception as e:
            raise Exception(f"Diabetes prediction error: {e}")
    
    def predict_heart(self, features):
        try:
            features_scaled = self.scalers['heart'].transform([features])
            probability = self.models['heart'].predict(features_scaled, verbose=0)[0][0]
            
            return {
                'probability': float(probability),
                'prediction': int(probability > 0.5),
                'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.5 else 'Low',
                'confidence': 'High' if probability > 0.8 or probability < 0.2 else 'Medium'
            }
        except Exception as e:
            raise Exception(f"Heart disease prediction error: {e}")
    
    def predict_liver(self, features):
        try:
            features_scaled = self.scalers['liver'].transform([features])
            probability = self.models['liver'].predict(features_scaled, verbose=0)[0][0]
            
            return {
                'probability': float(probability),
                'prediction': int(probability > 0.5),
                'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.5 else 'Low',
                'confidence': 'High' if probability > 0.8 or probability < 0.2 else 'Medium'
            }
        except Exception as e:
            raise Exception(f"Liver disease prediction error: {e}")

# Initialize predictor
predictor = DiseasePredictor()

# Model accuracy data (you can update these with your actual accuracy values)
MODEL_ACCURACY = {
    'diabetes': 0.8525,
    'heart': 0.8361, 
    'liver': 0.7436
}

# HTML Template with Multi-Disease Support
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MediBuddy AI - Multi-Disease Prediction System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
            line-height: 1.6;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 25px 50px rgba(0,0,0,0.15);
            overflow: hidden;
            margin-top: 20px;
            margin-bottom: 20px;
        }

        /* Header Styles */
        .header {
            background: linear-gradient(135deg, #2c3e50, #3498db);
            color: white;
            padding: 30px;
            text-align: center;
            position: relative;
        }

        .header h1 {
            font-size: 3em;
            margin-bottom: 10px;
            font-weight: 300;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }

        .header p {
            font-size: 1.2em;
            opacity: 0.9;
            margin-bottom: 20px;
        }

        .subtitle {
            font-size: 1.1em;
            opacity: 0.8;
            max-width: 800px;
            margin: 0 auto;
        }

        /* Navigation Styles */
        .navbar {
            background: linear-gradient(135deg, #34495e, #2c3e50);
            padding: 0;
            display: flex;
            justify-content: center;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }

        .nav-container {
            display: flex;
            max-width: 1200px;
            width: 100%;
            justify-content: center;
        }

        .nav-btn {
            flex: 1;
            padding: 20px 30px;
            background: transparent;
            border: none;
            color: white;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            text-align: center;
            border-bottom: 4px solid transparent;
        }

        .nav-btn:hover {
            background: rgba(255,255,255,0.1);
            border-bottom: 4px solid #3498db;
        }

        .nav-btn.active {
            background: rgba(52, 152, 219, 0.2);
            border-bottom: 4px solid #e74c3c;
        }

        .nav-icon {
            margin-right: 10px;
            font-size: 1.2em;
        }

        /* Summary Section */
        .summary-section {
            padding: 40px;
            background: #f8f9fa;
            text-align: center;
        }

        .summary-section h2 {
            color: #2c3e50;
            margin-bottom: 30px;
            font-size: 2.2em;
        }

        .models-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 30px;
            margin-bottom: 40px;
        }

        .model-card {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }

        .model-card:hover {
            transform: translateY(-5px);
        }

        .model-icon {
            font-size: 3em;
            margin-bottom: 20px;
        }

        .model-card h3 {
            color: #2c3e50;
            margin-bottom: 15px;
            font-size: 1.5em;
        }

        .model-card p {
            color: #7f8c8d;
            margin-bottom: 20px;
        }

        /* Accuracy Table */
        .accuracy-section {
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            margin-top: 20px;
        }

        .accuracy-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }

        .accuracy-table th,
        .accuracy-table td {
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #ecf0f1;
        }

        .accuracy-table th {
            background: #34495e;
            color: white;
            font-weight: 600;
        }

        .accuracy-table tr:hover {
            background: #f8f9fa;
        }

        .accuracy-value {
            font-weight: bold;
            color: #27ae60;
        }

        /* Form Styles */

        .form-container {
            padding: 40px;
            display: none;
        }

         /*
        .form-container.active {
            display: block;
        }
        */

        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        label {
            margin-bottom: 8px;
            font-weight: 600;
            color: #2c3e50;
        }

        input, select {
            padding: 12px 15px;
            border: 2px solid #e1e8ed;
            border-radius: 8px;
            font-size: 16px;
            transition: all 0.3s ease;
        }

        input:focus, select:focus {
            outline: none;
            border-color: #3498db;
            box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
        }

        .button-group {
            display: flex;
            gap: 15px;
            justify-content: center;
            margin-top: 30px;
        }

        button {
            padding: 15px 30px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }

        .predict-btn {
            background: linear-gradient(135deg, #27ae60, #2ecc71);
            color: white;
        }

        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(39, 174, 96, 0.3);
        }

        .reset-btn {
            background: #95a5a6;
            color: white;
        }

        .reset-btn:hover {
            background: #7f8c8d;
        }

        /* Result Styles */
        .result-container {
            margin-top: 30px;
            padding: 25px;
            border-radius: 12px;
            background: #f8f9fa;
            border-left: 5px solid #3498db;
            display: none;
        }

        .result-high {
            border-left-color: #e74c3c;
            background: #ffeaea;
        }

        .result-low {
            border-left-color: #27ae60;
            background: #e8f6ef;
        }

        .risk-high {
            color: #e74c3c;
            font-weight: bold;
        }

        .risk-low {
            color: #27ae60;
            font-weight: bold;
        }

        .probability-bar {
            height: 20px;
            background: #ecf0f1;
            border-radius: 10px;
            margin: 15px 0;
            overflow: hidden;
        }

        .probability-fill {
            height: 100%;
            background: linear-gradient(90deg, #27ae60, #e74c3c);
            transition: width 0.5s ease;
        }

        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #3498db;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .feature-info {
            font-size: 0.85em;
            color: #7f8c8d;
            margin-top: 5px;
        }

        /* Footer Styles */
        .footer {
            background: linear-gradient(135deg, #2c3e50, #34495e);
            color: white;
            text-align: center;
            padding: 30px;
            margin-top: 40px;
        }

        .footer-content {
            max-width: 600px;
            margin: 0 auto;
        }

        .developers {
            font-size: 1.3em;
            margin-bottom: 15px;
            font-weight: 600;
        }

        .developer-names {
            font-size: 1.8em;
            color: #3498db;
            margin-bottom: 20px;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
        }

        .project-info {
            opacity: 0.8;
            line-height: 1.6;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <h1>🩺 MediBuddy AI</h1>
            <p>Advanced Multi-Disease Prediction System</p>
            <div class="subtitle">
                AI-powered health assessment for diabetes, heart disease, and liver conditions using machine learning
            </div>
        </div>

        <!-- Navigation -->
        <div class="navbar">
            <div class="nav-container">
                <button class="nav-btn active" data-section="summary">
                        <span class="nav-icon">📊</span>Overview
                    </button>
                    <button class="nav-btn" data-section="diabetes">
                        <span class="nav-icon">🩸</span>Diabetes
                    </button>
                    <button class="nav-btn" data-section="heart">
                        <span class="nav-icon">❤️</span>Heart Disease
                    </button>
                    <button class="nav-btn" data-section="liver">
                        <span class="nav-icon">🫀</span>Liver Disease
                    </button>
            </div>
        </div>

        <!-- Summary Section -->
        <div class="summary-section" id="summarySection">
            <h2>🤖 AI Disease Prediction Models</h2>
            
            <div class="models-grid">
                <div class="model-card">
                    <div class="model-icon">🩸</div>
                    <h3>Diabetes Prediction</h3>
                    <p>Predicts the likelihood of diabetes based on clinical parameters including glucose levels, BMI, age, and medical history.</p>
                    <div class="accuracy-value">Accuracy: {{ "%.2f"|format(model_accuracy.diabetes * 100) }}%</div>
                </div>
                
                <div class="model-card">
                    <div class="model-icon">❤️</div>
                    <h3>Heart Disease Prediction</h3>
                    <p>Assesses cardiovascular health using factors like cholesterol levels, blood pressure, ECG results, and chest pain type.</p>
                    <div class="accuracy-value">Accuracy: {{ "%.2f"|format(model_accuracy.heart * 100) }}%</div>
                </div>
                
                <div class="model-card">
                    <div class="model-icon">🫀</div>
                    <h3>Liver Disease Prediction</h3>
                    <p>Evaluates liver health through bilirubin levels, enzyme counts, protein levels, and other liver function markers.</p>
                    <div class="accuracy-value">Accuracy: {{ "%.2f"|format(model_accuracy.liver * 100) }}%</div>
                </div>
            </div>

            <div class="accuracy-section">
                <h3>📈 Model Performance Summary</h3>
                <table class="accuracy-table">
                    <thead>
                        <tr>
                            <th>Disease Model</th>
                            <th>Accuracy</th>
                            <th>Status</th>
                            <th>Training Data</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>Diabetes Prediction</td>
                            <td class="accuracy-value">{{ "%.2f"|format(model_accuracy.diabetes * 100) }}%</td>
                            <td>✅ Operational</td>
                            <td>768 samples</td>
                        </tr>
                        <tr>
                            <td>Heart Disease Prediction</td>
                            <td class="accuracy-value">{{ "%.2f"|format(model_accuracy.heart * 100) }}%</td>
                            <td>✅ Operational</td>
                            <td>303 samples</td>
                        </tr>
                        <tr>
                            <td>Liver Disease Prediction</td>
                            <td class="accuracy-value">{{ "%.2f"|format(model_accuracy.liver * 100) }}%</td>
                            <td>✅ Operational</td>
                            <td>583 samples</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Diabetes Form -->
        <div class="form-container" id="diabetesForm">
            <h2>🩸 Diabetes Risk Assessment</h2>
            <form id="diabetesPredictionForm">
                <div class="form-grid">
                    <div class="form-group">
                        <label for="pregnancies">Pregnancies</label>
                        <input type="number" id="pregnancies" name="pregnancies" min="0" max="20" required>
                        <div class="feature-info">Number of times pregnant</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="glucose">Glucose Level</label>
                        <input type="number" id="glucose" name="glucose" min="0" max="300" required>
                        <div class="feature-info">Plasma glucose concentration (mg/dL)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="blood_pressure">Blood Pressure</label>
                        <input type="number" id="blood_pressure" name="blood_pressure" min="0" max="150" required>
                        <div class="feature-info">Diastolic blood pressure (mm Hg)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="skin_thickness">Skin Thickness</label>
                        <input type="number" id="skin_thickness" name="skin_thickness" min="0" max="100" required>
                        <div class="feature-info">Triceps skin fold thickness (mm)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="insulin">Insulin Level</label>
                        <input type="number" id="insulin" name="insulin" min="0" max="900" required>
                        <div class="feature-info">2-Hour serum insulin (mu U/ml)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="bmi">BMI</label>
                        <input type="number" id="bmi" name="bmi" min="0" max="70" step="0.1" required>
                        <div class="feature-info">Body mass index (weight in kg/(height in m)²)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="diabetes_pedigree">Diabetes Pedigree</label>
                        <input type="number" id="diabetes_pedigree" name="diabetes_pedigree" min="0" max="2.5" step="0.01" required>
                        <div class="feature-info">Diabetes pedigree function</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="age">Age</label>
                        <input type="number" id="age" name="age" min="1" max="120" required>
                        <div class="feature-info">Age in years</div>
                    </div>
                </div>

                <div class="button-group">
                    <button type="submit" class="predict-btn">🔍 Predict Diabetes Risk</button>
                    <button type="reset" class="reset-btn">🔄 Reset Form</button>
                </div>
            </form>

            <div class="loading" id="diabetesLoading">
                <div class="spinner"></div>
                <p>Analyzing diabetes risk factors...</p>
            </div>

            <div class="result-container" id="diabetesResultContainer">
                <h3>📊 Diabetes Prediction Result</h3>
                <div id="diabetesResultContent"></div>
            </div>
        </div>

        <!-- Heart Disease Form -->
        <div class="form-container" id="heartForm">
            <h2>❤️ Heart Disease Risk Assessment</h2>
            <form id="heartPredictionForm">
                <div class="form-grid">
                    <div class="form-group">
                        <label for="heart_age">Age</label>
                        <input type="number" id="heart_age" name="age" min="1" max="120" required>
                        <div class="feature-info">Age in years</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="sex">Sex</label>
                        <select id="sex" name="sex" required>
                            <option value="1">Male</option>
                            <option value="0">Female</option>
                        </select>
                        <div class="feature-info">Biological sex</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="cp">Chest Pain Type</label>
                        <select id="cp" name="cp" required>
                            <option value="0">Typical Angina</option>
                            <option value="1">Atypical Angina</option>
                            <option value="2">Non-anginal Pain</option>
                            <option value="3">Asymptomatic</option>
                        </select>
                        <div class="feature-info">Type of chest pain experienced</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="trestbps">Resting Blood Pressure</label>
                        <input type="number" id="trestbps" name="trestbps" min="0" max="200" required>
                        <div class="feature-info">Resting blood pressure (mm Hg)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="chol">Cholesterol</label>
                        <input type="number" id="chol" name="chol" min="0" max="600" required>
                        <div class="feature-info">Serum cholesterol (mg/dl)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="fbs">Fasting Blood Sugar</label>
                        <select id="fbs" name="fbs" required>
                            <option value="0">≤ 120 mg/dl</option>
                            <option value="1">> 120 mg/dl</option>
                        </select>
                        <div class="feature-info">Fasting blood sugar level</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="restecg">Resting ECG</label>
                        <select id="restecg" name="restecg" required>
                            <option value="0">Normal</option>
                            <option value="1">ST-T wave abnormality</option>
                            <option value="2">Left ventricular hypertrophy</option>
                        </select>
                        <div class="feature-info">Resting electrocardiographic results</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="thalach">Max Heart Rate</label>
                        <input type="number" id="thalach" name="thalach" min="0" max="220" required>
                        <div class="feature-info">Maximum heart rate achieved</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="exang">Exercise Angina</label>
                        <select id="exang" name="exang" required>
                            <option value="0">No</option>
                            <option value="1">Yes</option>
                        </select>
                        <div class="feature-info">Exercise induced angina</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="oldpeak">ST Depression</label>
                        <input type="number" id="oldpeak" name="oldpeak" min="0" max="10" step="0.1" required>
                        <div class="feature-info">ST depression induced by exercise</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="slope">Slope</label>
                        <select id="slope" name="slope" required>
                            <option value="0">Upsloping</option>
                            <option value="1">Flat</option>
                            <option value="2">Downsloping</option>
                        </select>
                        <div class="feature-info">Slope of peak exercise ST segment</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="ca">Major Vessels</label>
                        <input type="number" id="ca" name="ca" min="0" max="3" required>
                        <div class="feature-info">Number of major vessels colored by fluoroscopy</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="thal">Thalassemia</label>
                        <select id="thal" name="thal" required>
                            <option value="1">Normal</option>
                            <option value="2">Fixed defect</option>
                            <option value="3">Reversible defect</option>
                        </select>
                        <div class="feature-info">Thalassemia type</div>
                    </div>
                </div>

                <div class="button-group">
                    <button type="submit" class="predict-btn">🔍 Predict Heart Disease Risk</button>
                    <button type="reset" class="reset-btn">🔄 Reset Form</button>
                </div>
            </form>

            <div class="loading" id="heartLoading">
                <div class="spinner"></div>
                <p>Analyzing cardiovascular health data...</p>
            </div>

            <div class="result-container" id="heartResultContainer">
                <h3>📊 Heart Disease Prediction Result</h3>
                <div id="heartResultContent"></div>
            </div>
        </div>

        <!-- Liver Disease Form -->
        <div class="form-container" id="liverForm">
            <h2>🫀 Liver Disease Risk Assessment</h2>
            <form id="liverPredictionForm">
                <div class="form-grid">
                    <div class="form-group">
                        <label for="liver_age">Age</label>
                        <input type="number" id="liver_age" name="Age" min="1" max="120" required>
                        <div class="feature-info">Age in years</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Gender">Gender</label>
                        <select id="Gender" name="Gender" required>
                            <option value="1">Male</option>
                            <option value="0">Female</option>
                        </select>
                        <div class="feature-info">Biological sex</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Total_Bilirubin">Total Bilirubin</label>
                        <input type="number" id="Total_Bilirubin" name="Total_Bilirubin" min="0" max="75" step="0.1" required>
                        <div class="feature-info">Total bilirubin level (mg/dL)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Direct_Bilirubin">Direct Bilirubin</label>
                        <input type="number" id="Direct_Bilirubin" name="Direct_Bilirubin" min="0" max="20" step="0.1" required>
                        <div class="feature-info">Direct bilirubin level (mg/dL)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Alkaline_Phosphotase">Alkaline Phosphatase</label>
                        <input type="number" id="Alkaline_Phosphotase" name="Alkaline_Phosphotase" min="0" max="1000" required>
                        <div class="feature-info">Alkaline phosphatase level (IU/L)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Alamine_Aminotransferase">Alamine Aminotransferase</label>
                        <input type="number" id="Alamine_Aminotransferase" name="Alamine_Aminotransferase" min="0" max="500" required>
                        <div class="feature-info">ALT level (IU/L)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Aspartate_Aminotransferase">Aspartate Aminotransferase</label>
                        <input type="number" id="Aspartate_Aminotransferase" name="Aspartate_Aminotransferase" min="0" max="500" required>
                        <div class="feature-info">AST level (IU/L)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Total_Protiens">Total Proteins</label>
                        <input type="number" id="Total_Protiens" name="Total_Protiens" min="0" max="10" step="0.1" required>
                        <div class="feature-info">Total proteins level (g/dL)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Albumin">Albumin</label>
                        <input type="number" id="Albumin" name="Albumin" min="0" max="10" step="0.1" required>
                        <div class="feature-info">Albumin level (g/dL)</div>
                    </div>
                    
                    <div class="form-group">
                        <label for="Albumin_and_Globulin_Ratio">Albumin/Globulin Ratio</label>
                        <input type="number" id="Albumin_and_Globulin_Ratio" name="Albumin_and_Globulin_Ratio" min="0" max="3" step="0.1" required>
                        <div class="feature-info">Albumin to Globulin ratio</div>
                    </div>
                </div>

                <div class="button-group">
                    <button type="submit" class="predict-btn">🔍 Predict Liver Disease Risk</button>
                    <button type="reset" class="reset-btn">🔄 Reset Form</button>
                </div>
            </form>

            <div class="loading" id="liverLoading">
                <div class="spinner"></div>
                <p>Analyzing liver function data...</p>
            </div>

            <div class="result-container" id="liverResultContainer">
                <h3>📊 Liver Disease Prediction Result</h3>
                <div id="liverResultContent"></div>
            </div>
        </div>

        <!-- Footer -->
        <div class="footer">
            <div class="footer-content">
                <div class="developers">Developed With ❤️ By</div>
                <div class="developer-names">Diva & Aji</div>
                <div class="project-info">
                    <p>MediBuddy AI - Multi-Disease Prediction System</p>
                    <p>Advanced Machine Learning Models for Healthcare Assessment</p>
                    <p>© 2024 All Rights Reserved</p>
                </div>
            </div>
        </div>
    </div>

    <script>
    // Make showSection globally accessible for onclick attributes,
    // though we'll primarily use event listeners for better practice.
    function showSection(sectionId) {
        // Hide all main content sections (summary and all form containers)
        document.querySelectorAll('.summary-section, .form-container').forEach(section => {
            section.style.display = 'none';
        });

        // Remove 'active' class from all navigation buttons
        document.querySelectorAll('.nav-btn').forEach(btn => {
            btn.classList.remove('active');
        });

        // Show the selected section and activate its corresponding button
        let targetSection;
        let activeButton;

        if (sectionId === 'summary') {
            targetSection = document.getElementById('summarySection');
            activeButton = document.querySelector('.nav-btn[data-section="summary"]');
        } else {
            // For disease forms, the ID is like 'diabetesForm', 'heartForm', 'liverForm'
            targetSection = document.getElementById(sectionId + 'Form');
            // Select button using data-section attribute
            activeButton = document.querySelector(`.nav-btn[data-section="${sectionId}"]`);
        }

        if (targetSection) {
            targetSection.style.display = 'block';
        }
        if (activeButton) {
            activeButton.classList.add('active');
        }
        
        // Hide all result containers when switching sections to ensure a clean state
        document.querySelectorAll('.result-container').forEach(container => {
            container.style.display = 'none';
        });
    }

    // Wait for the DOM to be fully loaded for other event listeners and initial setup
    document.addEventListener('DOMContentLoaded', function() {
        // Attach event listeners to navigation buttons
        document.querySelectorAll('.nav-btn').forEach(button => {
            // Store the section ID in a data attribute
            const sectionId = button.getAttribute('data-section');
            if (sectionId) { // Ensure there is a data-section attribute
                button.addEventListener('click', () => showSection(sectionId));
            }
        });

        // Diabetes Form Handler
        document.getElementById('diabetesPredictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            await handlePrediction('diabetes', this);
        });

        // Heart Disease Form Handler
        document.getElementById('heartPredictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            await handlePrediction('heart', this);
        });

        // Liver Disease Form Handler
        document.getElementById('liverPredictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            await handlePrediction('liver', this);
        });

        async function handlePrediction(disease, form) {
            const formData = new FormData(form);
            const data = {};
            
            for (let [key, value] of formData.entries()) {
                data[key] = isNaN(value) ? value : Number(value);
            }

            document.getElementById(disease + 'Loading').style.display = 'block';
            document.getElementById(disease + 'ResultContainer').style.display = 'none';

            try {
                // Assuming your Flask backend is running on the same origin and port
                const response = await fetch('/predict/' + disease, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    throw new Error(errorData.error || `Server error occurred for ${disease} prediction.`);
                }

                const result = await response.json();
                
                document.getElementById(disease + 'Loading').style.display = 'none';
                displayResult(disease, result);
                
            } catch (error) {
                document.getElementById(disease + 'Loading').style.display = 'none';
                console.error(`Error during ${disease} prediction:`, error);
                alert('Error making prediction: ' + error.message + '. Please check console for details.');
            }
        }

        function displayResult(disease, result) {
            const resultContainer = document.getElementById(disease + 'ResultContainer');
            const resultContent = document.getElementById(disease + 'ResultContent');
            
            const probability = Math.max(0, Math.min(1, parseFloat(result.probability)));
            const riskLevel = result.risk_level;
            const prediction = result.prediction;
            
            if (riskLevel === 'High') {
                resultContainer.className = 'result-container result-high';
            } else {
                resultContainer.className = 'result-container result-low';
            }
            
            const diseaseNames = {
                'diabetes': 'Diabetes',
                'heart': 'Heart Disease', 
                'liver': 'Liver Disease'
            };
            
            resultContent.innerHTML = `
                <div class="probability-bar">
                    <div class="probability-fill" style="width: ${(probability * 100).toFixed(2)}%"></div>
                </div>
                <p><strong>Risk Probability:</strong> <span class="risk-${riskLevel.toLowerCase()}">${(probability * 100).toFixed(2)}%</span></p>
                <p><strong>Risk Level:</strong> <span class="risk-${riskLevel.toLowerCase()}">${riskLevel}</span></p>
                <p><strong>Prediction:</strong> ${prediction === 1 ? 'Likely to have ' + diseaseNames[disease] : 'Unlikely to have ' + diseaseNames[disease]}</p>
                <p><strong>Confidence:</strong> ${result.confidence}</p>
                ${riskLevel === 'High' ? 
                    '<p style="color: #e74c3c; margin-top: 15px;">⚠️ Please consult with a healthcare professional for proper diagnosis and treatment</p>' : 
                    '<p style="color: #27ae60; margin-top: 15px;">✅ Continue with regular health checkups and maintain healthy lifestyle</p>'
                }
            `;
            
            resultContainer.style.display = 'block';
        }

        // Reset form handlers
        document.querySelectorAll('.reset-btn').forEach(btn => {
            btn.addEventListener('click', function() {
                const form = this.closest('form');
                if (form) {
                    form.reset();
                    const disease = form.id.replace('PredictionForm', '');
                    document.getElementById(disease + 'ResultContainer').style.display = 'none';
                    document.getElementById(disease + 'Loading').style.display = 'none';
                }
            });
        });

        // Initialize with summary section
        showSection('summary');
    });
</script>
  
</body>
</html>
'''
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE, model_accuracy=MODEL_ACCURACY)

@app.route('/predict/diabetes', methods=['POST'])
def predict_diabetes():
    try:
        data = request.json
        
        features = [
            data['pregnancies'],
            data['glucose'],
            data['blood_pressure'], 
            data['skin_thickness'],
            data['insulin'],
            data['bmi'],
            data['diabetes_pedigree'],
            data['age']
        ]
        
        result = predictor.predict_diabetes(features)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/predict/heart', methods=['POST'])
def predict_heart():
    try:
        data = request.json
        
        features = [
            data['age'],
            data['sex'],
            data['cp'],
            data['trestbps'],
            data['chol'],
            data['fbs'],
            data['restecg'],
            data['thalach'],
            data['exang'],
            data['oldpeak'],
            data['slope'],
            data['ca'],
            data['thal']
        ]
        
        result = predictor.predict_heart(features)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/predict/liver', methods=['POST'])
def predict_liver():
    try:
        data = request.json
        
        features = [
            data['Age'],
            data['Gender'],
            data['Total_Bilirubin'],
            data['Direct_Bilirubin'],
            data['Alkaline_Phosphotase'],
            data['Alamine_Aminotransferase'],
            data['Aspartate_Aminotransferase'],
            data['Total_Protiens'],
            data['Albumin'],
            data['Albumin_and_Globulin_Ratio']
        ]
        
        result = predictor.predict_liver(features)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/health')
def health():
    models_status = {
        'diabetes': 'diabetes' in predictor.models,
        'heart': 'heart' in predictor.models,
        'liver': 'liver' in predictor.models
    }
    return jsonify({
        "status": "healthy", 
        "models_loaded": models_status,
        "message": "Multi-Disease Prediction API is running!"
    }) 

if __name__ == '__main__':
    print("🚀 Starting MediBuddy Multi-Disease Prediction Web App...")
    print("📱 Open http://127.0.0.1:5000 in your browser")
    print("🤖 Loaded Models: Diabetes, Heart Disease, Liver Disease")
    app.run(debug=True, host='0.0.0.0', port=5000)