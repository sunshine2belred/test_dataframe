# Account Takeover (ATO) Detection Dataset - Quick Start Guide

## Files Created

1. **ato_detection_sample.csv** - 1000 sample login records with ATO labels
2. **ato_sample_generator_simple.py** - Dataset generator (no dependencies)
3. **ato_analysis_examples.py** - Comprehensive ML analysis examples
4. **ato_detection_sample.py** - Full-featured generator (requires pandas/numpy)

## Dataset Overview

- **Total Records**: 1,000 login events
- **ATO Cases**: 223 (22.3%)
- **Legitimate Logins**: 777 (77.7%)

## Features (22 total)

### Identifiers (not used in models)
- `login_id`: Unique login event ID
- `user_id`: User identifier
- `username`: User account name
- `email`: User email

### Metadata
- `login_timestamp`: When login occurred
- `device_type`: mobile, desktop, tablet
- `device_id`: Device identifier
- `ip_address`: Login IP address
- `browser`: Browser type
- `operating_system`: Device OS
- `location_city`: Login location city
- `location_country`: Login location country

### Behavioral Features
- `login_hour`: Hour of day (0-23)
- `time_since_last_login_hours`: Time gap since previous login
- `number_of_logins_24h`: Login frequency in 24 hours
- `failed_login_attempts_24h`: Failed attempts in 24 hours
- `velocity_logins_per_hour`: Rapid consecutive logins
- `email_verified`: Email verification status (0/1)
- `account_age_days`: Days since account creation

### Risk Indicators
- `unusual_location`: Unusual login location flag (0/1)
- `device_change`: Different device used flag (0/1)

### Target Label
- `ATO`: Binary classification (0=Legitimate, 1=Account Takeover)

## Key ATO Indicators

Logins marked as ATO typically have:
- ✓ High failed login attempts (2-15 attempts)
- ✓ High login velocity (3-10 logins/hour)
- ✓ Unusual location flag (1)
- ✓ Device changes (1)
- ✓ Off-hour logins (0-5 or 23 hours)
- ✓ Very short time since last login (<2 hours)

Legitimate logins typically have:
- ✓ Few/no failed attempts (0-2)
- ✓ Normal login velocity (0-2 logins/hour)
- ✓ Normal locations (0)
- ✓ Same devices (0)
- ✓ Normal business hours (6-22)
- ✓ Longer time gaps between logins (24-168 hours)

## Usage Examples

### 1. Load and Explore
```python
import pandas as pd

df = pd.read_csv('ato_detection_sample.csv')
print(df.shape)  # (1000, 22)
print(df['ATO'].value_counts())  # 0: 777, 1: 223
```

### 2. Quick Statistics
```python
# Compare feature means
df.groupby('ATO')['failed_login_attempts_24h'].mean()
df.groupby('ATO')['velocity_logins_per_hour'].mean()
df.groupby('ATO')['unusual_location'].mean()
```

### 3. Feature Correlation
```python
df.corr()['ATO'].sort_values(ascending=False)
```

### 4. Data Preparation
```python
# Drop non-predictive features
X = df.drop(['ATO', 'login_id', 'user_id', 'username', 'email', 
             'login_timestamp', 'device_id', 'ip_address'], axis=1)
y = df['ATO']

# One-hot encode categorical features
X = pd.get_dummies(X, columns=['device_type', 'browser', 'operating_system', 
                                'location_city', 'location_country'], drop_first=True)
```

### 5. Train ML Model
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                      random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
score = model.score(X_test, y_test)
pred_proba = model.predict_proba(X_test)[:, 1]
```

### 6. Heuristic Risk Scoring
```python
def calc_risk_score(row):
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

df['risk_score'] = df.apply(calc_risk_score, axis=1)
df[df['risk_score'] > 50]  # High-risk logins
```

## Modeling Approaches

### Baseline Models
- **Logistic Regression**: Interpretable, baseline performance
- **Decision Tree**: Non-linear relationships
- **Random Forest**: Better handling of non-linear patterns
- **XGBoost**: High performance, requires tuning

### Evaluation Metrics
- **Precision**: Of predicted ATOs, how many are correct?
- **Recall**: Of all ATOs, how many did we catch?
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Overall model discrimination ability
- **Confusion Matrix**: TP, TN, FP, FN breakdown

### Class Imbalance Handling
- **Stratified split**: Maintain 22% ATO rate in train/test
- **Class weights**: Penalize FN more than FP
- **SMOTE**: Synthetic minority oversampling
- **Threshold tuning**: Adjust decision boundary (e.g., 0.4 instead of 0.5)

## Data Characteristics

### Missing Values
None - all features are complete

### Feature Types
- **Binary**: unusual_location, device_change, email_verified, ATO
- **Categorical**: device_type, browser, operating_system, location_city, location_country
- **Numeric**: login_hour, time_since_last_login_hours, number_of_logins_24h, 
  failed_login_attempts_24h, velocity_logins_per_hour, account_age_days

### Imbalance Ratio
77.7% legitimate vs 22.3% ATO - moderate imbalance

## Recommendations for Production

1. **Real-time Scoring**: Implement model inference as logins occur
2. **Feature Engineering**: Add more temporal patterns, geographic patterns
3. **Ensemble Methods**: Combine multiple models for robustness
4. **Monitoring**: Track model performance over time
5. **Retraining**: Update models with new attack patterns
6. **Feedback Loop**: Collect true labels for model improvement
7. **Risk Tiers**: Create risk levels (low/medium/high) instead of binary
8. **Multi-modal Detection**: Combine with other signals (email, SMS verification)

## File Paths

- Dataset: `/Users/yangxue/ato_detection_sample.csv`
- Generator: `/Users/yangxue/ato_sample_generator_simple.py`
- Analysis: `/Users/yangxue/ato_analysis_examples.py`
- ML Examples: `/Users/yangxue/ato_detection_sample.py`

## Quick Start Commands

```bash
# Generate the dataset
python3 ato_sample_generator_simple.py

# View data
head -20 ato_detection_sample.csv

# Run analysis (requires pandas, scikit-learn)
python3 ato_analysis_examples.py

# Load in Python
python3 -c "import pandas as pd; df = pd.read_csv('ato_detection_sample.csv'); print(df.describe())"
```

## Feature Distribution Example

For login_hour:
- Legitimate: 6-22 (business hours)
- ATO: 0-23 (uniform)

For failed_login_attempts_24h:
- Legitimate: 0-2
- ATO: 2-15

For velocity_logins_per_hour:
- Legitimate: 0-2
- ATO: 3-10

For unusual_location:
- Legitimate: mostly 0 (normal)
- ATO: more 1s (unusual)

---

**Created**: 2026-05-17
**Format**: CSV (1000 rows × 22 columns)
**Use Case**: Account Takeover Detection / Binary Classification
