"""
Account Takeover (ATO) Detection - Data Analysis & Model Examples
Guide for working with the ATO dataset
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ============================================================================
# LOAD AND EXPLORE THE DATASET
# ============================================================================

print("\n" + "="*80)
print("LOADING DATA")
print("="*80)

df = pd.read_csv('ato_detection_sample.csv')

print("\nDataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\n" + "="*80)
print("DATA TYPES")
print("="*80)
print(df.dtypes)

print("\n" + "="*80)
print("ATO LABEL DISTRIBUTION")
print("="*80)
print(df['ATO'].value_counts())
print("\nATO Rate: {:.2f}%".format(df['ATO'].sum() / len(df) * 100))
print("Legitimate Rate: {:.2f}%".format((1 - df['ATO'].sum() / len(df)) * 100))


# ============================================================================
# FEATURE ANALYSIS - COMPARE ATO VS LEGITIMATE
# ============================================================================

print("\n" + "="*80)
print("FEATURE COMPARISON: ATO vs LEGITIMATE")
print("="*80)

comparison_features = [
    'failed_login_attempts_24h', 'unusual_location', 'device_change',
    'velocity_logins_per_hour', 'time_since_last_login_hours', 'login_hour'
]

for feature in comparison_features:
    print("\n{} Statistics:".format(feature))
    stats = df.groupby('ATO')[feature].agg(['count', 'mean', 'std', 'min', 'max'])
    print(stats)


# ============================================================================
# MISSING VALUES CHECK
# ============================================================================

print("\n" + "="*80)
print("MISSING VALUES")
print("="*80)
null_count = df.isnull().sum()
print("\nNull counts by column:")
print(null_count[null_count > 0])
if null_count.sum() == 0:
    print("No missing values!")


# ============================================================================
# SAMPLE RECORDS
# ============================================================================

print("\n" + "="*80)
print("SAMPLE ATO CASE (High Risk Login)")
print("="*80)
ato_sample = df[df['ATO'] == 1].iloc[0]
print(ato_sample)

print("\n" + "="*80)
print("SAMPLE LEGITIMATE LOGIN")
print("="*80)
legit_sample = df[df['ATO'] == 0].iloc[0]
print(legit_sample)


# ============================================================================
# HEURISTIC RISK SCORING
# ============================================================================

print("\n" + "="*80)
print("HEURISTIC RISK SCORE (0-100)")
print("="*80)

def calculate_ato_risk_score(row):
    """Calculate ATO risk score based on features"""
    score = 0
    score += min(row['failed_login_attempts_24h'] * 2, 30)
    score += min(row['velocity_logins_per_hour'] * 3, 25)
    score += row['unusual_location'] * 15
    score += row['device_change'] * 15
    if row['login_hour'] < 6 or row['login_hour'] > 22:
        score += 10
    if row['time_since_last_login_hours'] < 2:
        score += 5
    return min(score, 100)

df['risk_score'] = df.apply(calculate_ato_risk_score, axis=1)

print("\nRisk Score Distribution by ATO Label:")
print(df[['risk_score', 'ATO']].groupby('ATO')['risk_score'].describe())

print("\n\nHigh Risk vs ATO Classification:")
print(pd.crosstab(df['risk_score'] >= 50, df['ATO'], margins=True))


# ============================================================================
# FEATURE CORRELATION WITH ATO
# ============================================================================

print("\n" + "="*80)
print("FEATURE CORRELATION WITH ATO LABEL")
print("="*80)

numeric_df = df[['failed_login_attempts_24h', 'unusual_location', 'device_change',
                 'velocity_logins_per_hour', 'time_since_last_login_hours', 
                 'login_hour', 'email_verified', 'account_age_days', 'ATO']]

correlation = numeric_df.corr()['ATO'].sort_values(ascending=False)
print("\nFeature correlations with ATO (sorted):")
print(correlation)


# ============================================================================
# STATISTICS SUMMARY
# ============================================================================

print("\n" + "="*80)
print("STATISTICAL SUMMARY")
print("="*80)

ato_cases = df[df['ATO'] == 1]
legit_cases = df[df['ATO'] == 0]

print("\nTotal records: {}".format(len(df)))
print("ATO cases: {} ({:.2f}%)".format(len(ato_cases), len(ato_cases)/len(df)*100))
print("Legitimate cases: {} ({:.2f}%)".format(len(legit_cases), len(legit_cases)/len(df)*100))

print("\n" + "-"*80)
print("DEVICE TYPE DISTRIBUTION")
print("-"*80)
print("\nAll logins by device type:")
print(df['device_type'].value_counts())
print("\nATO cases by device type:")
print(ato_cases['device_type'].value_counts())
print("\nLegitimate cases by device type:")
print(legit_cases['device_type'].value_counts())

print("\n" + "-"*80)
print("GEOGRAPHIC DISTRIBUTION")
print("-"*80)
print("\nTop 5 countries for ATO cases:")
print(ato_cases['location_country'].value_counts().head())
print("\nTop 5 countries for legitimate logins:")
print(legit_cases['location_country'].value_counts().head())

print("\n" + "-"*80)
print("BROWSER DISTRIBUTION")
print("-"*80)
print("\nBrowser usage - All logins:")
print(df['browser'].value_counts())
print("\nBrowser usage - ATO cases:")
print(ato_cases['browser'].value_counts())


# ============================================================================
# DATA PREPARATION FOR ML
# ============================================================================

print("\n" + "="*80)
print("PREPARING DATA FOR MACHINE LEARNING")
print("="*80)

X = df.drop(['ATO', 'login_id', 'user_id', 'username', 'email', 'login_timestamp', 
             'device_id', 'ip_address'], axis=1)
y = df['ATO']

print("\nFeatures shape: {}".format(X.shape))
print("Labels shape: {}".format(y.shape))
print("\nNumeric features before encoding: {}".format(list(X.select_dtypes(include=[np.number]).columns)))
print("Categorical features: {}".format(list(X.select_dtypes(include=['object']).columns)))

# One-hot encode categorical features
categorical_features = ['device_type', 'browser', 'operating_system', 
                        'location_city', 'location_country']
X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)

print("\nShape after one-hot encoding: {}".format(X_encoded.shape))
print("Total features after encoding: {}".format(X_encoded.shape[1]))


# ============================================================================
# TRAIN-TEST SPLIT
# ============================================================================

print("\n" + "="*80)
print("TRAIN-TEST SPLIT (70-30)")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

print("\nTraining set size: {} ({:.2f}%)".format(len(X_train), len(X_train)/len(df)*100))
print("Test set size: {} ({:.2f}%)".format(len(X_test), len(X_test)/len(df)*100))
print("\nTraining set ATO rate: {:.2f}%".format(y_train.sum()/len(y_train)*100))
print("Test set ATO rate: {:.2f}%".format(y_test.sum()/len(y_test)*100))

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nScaled training data shape: {}".format(X_train_scaled.shape))
print("Scaled test data shape: {}".format(X_test_scaled.shape))


# ============================================================================
# MODEL TRAINING - LOGISTIC REGRESSION
# ============================================================================

print("\n" + "="*80)
print("MODEL TRAINING - LOGISTIC REGRESSION")
print("="*80)

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\nModel training complete!")
print("Training accuracy: {:.4f}".format(model.score(X_train_scaled, y_train)))
print("Test accuracy: {:.4f}".format(model.score(X_test_scaled, y_test)))

print("\n" + "="*80)
print("CLASSIFICATION REPORT")
print("="*80)
print(classification_report(y_test, y_pred, target_names=['Legitimate', 'ATO']))

print("="*80)
print("CONFUSION MATRIX")
print("="*80)
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\nTN (True Negatives): {}".format(cm[0, 0]))
print("FP (False Positives): {}".format(cm[0, 1]))
print("FN (False Negatives): {}".format(cm[1, 0]))
print("TP (True Positives): {}".format(cm[1, 1]))

roc_auc = roc_auc_score(y_test, y_pred_proba)
print("\n" + "="*80)
print("ROC-AUC SCORE: {:.4f}".format(roc_auc))
print("="*80)


# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================

print("\n" + "="*80)
print("FEATURE IMPORTANCE (Logistic Regression Coefficients)")
print("="*80)

feature_importance = pd.DataFrame({
    'feature': X_train_scaled.columns,
    'coefficient': model.coef_[0]
})
feature_importance['abs_coefficient'] = np.abs(feature_importance['coefficient'])
feature_importance = feature_importance.sort_values('abs_coefficient', ascending=False)

print("\nTop 15 Most Important Features:")
print(feature_importance.head(15)[['feature', 'coefficient']])


# ============================================================================
# PREDICTION EXAMPLES
# ============================================================================

print("\n" + "="*80)
print("PREDICTION EXAMPLES")
print("="*80)

# High-risk prediction
high_risk_idx = y_test[y_test == 1].index[0]
high_risk_test_idx = list(X_test.index).index(high_risk_idx)
prediction = model.predict(X_test_scaled[high_risk_test_idx:high_risk_test_idx+1])[0]
probability = model.predict_proba(X_test_scaled[high_risk_test_idx:high_risk_test_idx+1])[0]

print("\nPrediction Example 1 (Actual ATO case):")
print("Predicted: {}".format('ATO - HIGH RISK' if prediction == 1 else 'Legitimate'))
print("Probability of Legitimate: {:.4f}".format(probability[0]))
print("Probability of ATO: {:.4f}".format(probability[1]))
print("Risk Level: {}".format('HIGH' if probability[1] > 0.5 else 'LOW'))

# Low-risk prediction
low_risk_idx = y_test[y_test == 0].index[0]
low_risk_test_idx = list(X_test.index).index(low_risk_idx)
prediction = model.predict(X_test_scaled[low_risk_test_idx:low_risk_test_idx+1])[0]
probability = model.predict_proba(X_test_scaled[low_risk_test_idx:low_risk_test_idx+1])[0]

print("\nPrediction Example 2 (Actual Legitimate case):")
print("Predicted: {}".format('ATO - HIGH RISK' if prediction == 1 else 'Legitimate'))
print("Probability of Legitimate: {:.4f}".format(probability[0]))
print("Probability of ATO: {:.4f}".format(probability[1]))
print("Risk Level: {}".format('HIGH' if probability[1] > 0.5 else 'LOW'))


# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "="*80)
print("ANALYSIS SUMMARY")
print("="*80)
print("""
Dataset: 1000 login records
- 777 legitimate logins (77.7%)
- 223 ATO cases (22.3%)

Model: Logistic Regression
- Training Accuracy: {:.2f}%
- Test Accuracy: {:.2f}%
- ROC-AUC Score: {:.4f}

Key ATO Indicators:
✓ High failed login attempts
✓ Multiple rapid logins (high velocity)
✓ Unusual location flag
✓ Different device used
✓ Off-hour login times

Legitimate Login Characteristics:
✓ Few/no failed attempts
✓ Normal login velocity
✓ Same device typically used
✓ Business hours
✓ Reasonable time between logins
""".format(
    model.score(X_train_scaled, y_train) * 100,
    model.score(X_test_scaled, y_test) * 100,
    roc_auc
))

print("="*80)
