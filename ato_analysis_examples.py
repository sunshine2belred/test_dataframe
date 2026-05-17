"""
Account Takeover (ATO) Detection - Data Analysis & Model Examples
Guide for working with the ATO dataset
"""

# ============================================================================
# EXAMPLE 1: Loading and exploring the dataset with Pandas
# ============================================================================

import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv('ato_detection_sample.csv')

# Basic info
print("Dataset shape:", df.shape)
print("\nColumn names and types:")
print(df.dtypes)

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Label distribution
print("\n" + "="*80)
print("ATO Label Distribution:")
print("="*80)
print(df['ATO'].value_counts())
print(f"\nATO Rate: {df['ATO'].sum() / len(df) * 100:.2f}%")


# ============================================================================
# EXAMPLE 2: Feature Analysis - Compare ATO vs Legitimate
# ============================================================================

print("\n" + "="*80)
print("Feature Comparison: ATO vs Legitimate")
print("="*80)

comparison_features = [
    'failed_login_attempts_24h', 'unusual_location', 'device_change',
    'velocity_logins_per_hour', 'time_since_last_login_hours', 'login_hour'
]

for feature in comparison_features:
    print(f"\n{feature}:")
    print(df.groupby('ATO')[feature].agg(['count', 'mean', 'std', 'min', 'max']))


# ============================================================================
# EXAMPLE 3: Data Preparation for ML Model
# ============================================================================

print("\n" + "="*80)
print("Data Preparation for Machine Learning")
print("="*80)

# Separate features and labels
X = df.drop(['ATO', 'login_id', 'user_id', 'username', 'email', 'login_timestamp', 
             'device_id', 'ip_address'], axis=1)
y = df['ATO']

print(f"\nFeatures shape: {X.shape}")
print(f"Labels shape: {y.shape}")
print(f"\nNumeric features: {list(X.columns)}")

# Handle categorical variables (device_type, browser, operating_system, location info)
categorical_features = ['device_type', 'browser', 'operating_system', 
                        'location_city', 'location_country']

print(f"\nCategorical features to encode: {categorical_features}")

# One-hot encode categorical features
X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)
print(f"Shape after one-hot encoding: {X_encoded.shape}")


# ============================================================================
# EXAMPLE 4: Risk Scoring Based on Heuristics
# ============================================================================

print("\n" + "="*80)
print("Heuristic Risk Score (before ML model)")
print("="*80)

def calculate_ato_risk_score(row):
    """
    Calculate ATO risk score based on features (0-100)
    """
    score = 0
    
    # Failed login attempts (0-30 points)
    score += min(row['failed_login_attempts_24h'] * 2, 30)
    
    # Velocity (multiple logins per hour) (0-25 points)
    score += min(row['velocity_logins_per_hour'] * 3, 25)
    
    # Unusual location (15 points)
    score += row['unusual_location'] * 15
    
    # Device change (15 points)
    score += row['device_change'] * 15
    
    # Login outside normal hours (0-10 points)
    if row['login_hour'] < 6 or row['login_hour'] > 22:
        score += 10
    
    # Very recent logins (0-5 points)
    if row['time_since_last_login_hours'] < 2:
        score += 5
    
    return min(score, 100)

df['risk_score'] = df.apply(calculate_ato_risk_score, axis=1)

print("\nRisk Score Distribution:")
print(df[['risk_score', 'ATO']].groupby('ATO')['risk_score'].describe())

print("\nHigh Risk (score >= 50) vs ATO Label:")
print(pd.crosstab(df['risk_score'] >= 50, df['ATO'], margins=True))


# ============================================================================
# EXAMPLE 5: Feature Importance Indicators for ATO
# ============================================================================

print("\n" + "="*80)
print("Feature Correlation with ATO Label")
print("="*80)

# Select numeric features
numeric_df = df[['failed_login_attempts_24h', 'unusual_location', 'device_change',
                 'velocity_logins_per_hour', 'time_since_last_login_hours', 
                 'login_hour', 'email_verified', 'account_age_days', 'ATO']]

# Calculate correlation
correlation = numeric_df.corr()['ATO'].sort_values(ascending=False)
print("\nCorrelation with ATO label:")
print(correlation)


# ============================================================================
# EXAMPLE 6: Sample Statistics
# ============================================================================

print("\n" + "="*80)
print("Statistical Summary")
print("="*80)

ato_cases = df[df['ATO'] == 1]
legit_cases = df[df['ATO'] == 0]

print(f"\nTotal records: {len(df)}")
print(f"ATO cases: {len(ato_cases)} ({len(ato_cases)/len(df)*100:.2f}%)")
print(f"Legitimate cases: {len(legit_cases)} ({len(legit_cases)/len(df)*100:.2f}%)")

print("\n" + "-"*80)
print("Device Distribution:")
print("-"*80)
print("\nAll logins:")
print(df['device_type'].value_counts())
print("\nATO cases device type:")
print(ato_cases['device_type'].value_counts())
print("\nLegitimate cases device type:")
print(legit_cases['device_type'].value_counts())

print("\n" + "-"*80)
print("Geographic Distribution:")
print("-"*80)
print("\nTop countries for ATO cases:")
print(ato_cases['location_country'].value_counts().head(10))
print("\nTop countries for legitimate logins:")
print(legit_cases['location_country'].value_counts().head(10))


# ============================================================================
# EXAMPLE 7: Train-Test Split (for ML models)
# ============================================================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("\n" + "="*80)
print("Train-Test Split")
print("="*80)

# Prepare data
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTraining set size: {len(X_train)} ({len(X_train)/len(df)*100:.2f}%)")
print(f"Test set size: {len(X_test)} ({len(X_test)/len(df)*100:.2f}%)")
print(f"\nTraining set ATO rate: {y_train.sum()/len(y_train)*100:.2f}%")
print(f"Test set ATO rate: {y_test.sum()/len(y_test)*100:.2f}%")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nScaled training data shape: {X_train_scaled.shape}")
print(f"Scaled test data shape: {X_test_scaled.shape}")


# ============================================================================
# EXAMPLE 8: Quick Model Training (Logistic Regression)
# ============================================================================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("\n" + "="*80)
print("Model Training - Logistic Regression")
print("="*80)

# Train model
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Legitimate', 'ATO']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")


# ============================================================================
# EXAMPLE 9: Feature Importance
# ============================================================================

print("\n" + "="*80)
print("Feature Importance (from Logistic Regression)")
print("="*80)

feature_importance = pd.DataFrame({
    'feature': X_train_scaled.columns,
    'coefficient': model.coef_[0]
})
feature_importance['abs_coefficient'] = np.abs(feature_importance['coefficient'])
feature_importance = feature_importance.sort_values('abs_coefficient', ascending=False)

print("\nTop 15 most important features:")
print(feature_importance.head(15)[['feature', 'coefficient']])


# ============================================================================
# EXAMPLE 10: Making Predictions on New Data
# ============================================================================

print("\n" + "="*80)
print("Prediction Example on New Login")
print("="*80)

# Example new login record (must match training features)
new_login = X_test_scaled[0:1]  # Take first test example
prediction = model.predict(new_login)[0]
probability = model.predict_proba(new_login)[0]

print(f"\nPrediction: {'ATO - BLOCKED' if prediction == 1 else 'Legitimate - Allowed'}")
print(f"Probability of Legitimate: {probability[0]:.4f}")
print(f"Probability of ATO: {probability[1]:.4f}")
print(f"Risk Level: {'HIGH' if probability[1] > 0.5 else 'LOW'}")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("""
This example demonstrates:
1. Loading and exploring the ATO dataset
2. Comparing features between ATO and legitimate logins
3. Preparing data for machine learning
4. Creating heuristic risk scores
5. Analyzing feature correlations
6. Computing statistics
7. Splitting data for training/testing
8. Training a classification model
9. Evaluating model performance
10. Making predictions on new data

NEXT STEPS for production:
- Try other models (Random Forest, XGBoost, Neural Networks)
- Implement class weighting for imbalanced data
- Add more sophisticated feature engineering
- Cross-validation and hyperparameter tuning
- Real-time risk scoring pipeline
- Monitoring and model retraining
    """)
