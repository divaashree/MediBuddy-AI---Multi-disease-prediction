import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import joblib

def create_liver_model(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Load liver disease data - FIXED PATH (using raw string)
df = pd.read_csv(r"C:\DIVAKAR\Research_productivity\Medi_buddy\medibuddy-project\data\indian_liver_patient.csv")

print("Liver dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Define features and target
target_column = 'Dataset'

# Handle categorical variables
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Handle missing values if any
df = df.dropna()

X = df.drop(target_column, axis=1)
y = df[target_column]

# Note: For liver disease, sometimes 1 = liver patient, 2 = not liver patient
# Let's convert to binary: 1 = disease, 0 = no disease
if y.max() > 1:
    y = y.map({2: 0, 1: 1})  # Convert 2 to 0 (no disease), 1 to 1 (disease)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Get input dimension
input_dim = X_train.shape[1]

# Train model
model = create_liver_model(input_dim)
history = model.fit(X_train_scaled, y_train, epochs=10, batch_size=32, validation_split=0.2, verbose=1)

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Liver Disease Model Test Accuracy: {test_accuracy:.4f}")

# Save model and scaler
model.save('best_liver_model.h5')
joblib.dump(scaler, 'liver_scaler.pkl')

print("Liver disease model and scaler saved for production!")