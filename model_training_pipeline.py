import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ======================================================
# 1) Load Dataset
# ======================================================
file_path = "railway.csv" # تأكد من أن الملف في نفس مسار تشغيل الكود

try:
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(f"Error: The file was not found at {file_path}")
    raise

# ======================================================
# 2) Preprocessing & Robust Feature Engineering
# ======================================================
print("\nStarting Preprocessing...")

# Convert date columns to datetime objects
df["Date of Purchase"] = pd.to_datetime(df["Date of Purchase"])
df["Date of Journey"] = pd.to_datetime(df["Date of Journey"])

# Extract numeric features from dates
df["Purchase_Day"] = df["Date of Purchase"].dt.day
df["Purchase_Month"] = df["Date of Purchase"].dt.month
df["Journey_Day"] = df["Date of Journey"].dt.day
df["Journey_Month"] = df["Date of Journey"].dt.month

# Handle missing actual arrival times by assuming on-time arrival
# Unknown or cancelled arrivals have no observed delay.
df = df.loc[df["Journey Status"].ne("Cancelled")].copy()
def minutes(series):
    return pd.to_timedelta(series, errors="coerce").dt.total_seconds() / 60
df["Departure_Min"] = minutes(df["Departure Time"])
df["Arrival_Min"] = minutes(df["Arrival Time"])
actual = minutes(df["Actual Arrival Time"])
# Use the closest clock difference for journeys spanning midnight.
delay = (actual - df["Arrival_Min"] + 720) % 1440 - 720
df["Delay_Minutes"] = delay.clip(lower=0)
df = df.dropna(subset=["Delay_Minutes", "Departure_Min", "Arrival_Min"]).copy()

df["Delayed"] = (df["Delay_Minutes"] > 0).astype(int)
print("Target variable created. Class distribution:")
print(df["Delayed"].value_counts())


# ======================================================
# 3) Select Features (X) and Target (y)
# ======================================================

X = df[[
    "Purchase_Day", "Purchase_Month",
    "Journey_Day", "Journey_Month",
    "Departure_Min", "Arrival_Min",
    "Payment Method", "Ticket Type",
    "Departure Station", "Arrival Destination",
    "Railcard", "Ticket Class" # الخصائص المضافة
]]

y = df["Delayed"]

# Drop rows where Delay_Minutes calculation failed (if any)
X_clean = X.loc[df['Delay_Minutes'].notna()]
y_clean = y.loc[df['Delay_Minutes'].notna()]


# ======================================================
# 4) Build the Pipeline
# ======================================================

# Define column types (updated to include new features)
numeric_features = ["Purchase_Day", "Purchase_Month", "Journey_Day", "Journey_Month", "Departure_Min", "Arrival_Min"]
categorical_features = ["Payment Method", "Ticket Type", "Departure Station", "Arrival Destination", "Railcard", "Ticket Class"]

# 1. Pipeline for Numeric Data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# 2. Pipeline for Categorical Data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# 3. Combine both into a Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 4. Create the Final Model Pipeline (with class_weight='balanced')
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    # إضافة class_weight='balanced' لمعالجة عدم الاتزان
    ('classifier', RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')) 
])

# ======================================================
# 5) Train/Test Split
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_clean, test_size=0.2, random_state=42
)

# ======================================================
# 6) Train the Model
# ======================================================
print("\nTraining Random Forest Model (Balanced)...")
rf_pipeline.fit(X_train, y_train)
print("Training Complete.")

# ======================================================
# 7) Evaluate the Model
# ======================================================
y_pred = rf_pipeline.predict(X_test)

print("\n=== Random Forest Results (Balanced) ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report (Check Recall for '1'):")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ======================================================
# 8) Save the Model
# ======================================================
output_filename = "railway_delay_model_final_balanced.pkl"
joblib.dump(rf_pipeline, output_filename)

print(f"\nModel saved successfully to: {output_filename}")
print("You can now use this file to predict new trips.")
