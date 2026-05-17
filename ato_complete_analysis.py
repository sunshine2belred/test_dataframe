#!/usr/bin/env python3
"""
Account Takeover (ATO) Detection - Complete Analysis with Data
Reading and analyzing the ATO dataset
"""

import csv
from collections import defaultdict
import statistics

print("\n" + "="*80)
print("ACCOUNT TAKEOVER (ATO) DETECTION - DATA ANALYSIS")
print("="*80)

# Load the CSV data
filename = 'ato_detection_sample.csv'
data = []
headers = []

with open(filename, 'r') as f:
    reader = csv.DictReader(f)
    headers = reader.fieldnames
    for row in reader:
        data.append(row)

print("\nDataset loaded: {} records with {} fields".format(len(data), len(headers)))

# ============================================================================
# 1. DISPLAY FIRST 3 RECORDS
# ============================================================================

print("\n" + "="*80)
print("FIRST 3 RECORDS FROM DATASET")
print("="*80)

for idx in range(min(3, len(data))):
    print("\nRecord {}:".format(idx + 1))
    for key in headers:
        print("  {}: {}".format(key, data[idx][key]))

# ============================================================================
# 2. ATO LABEL DISTRIBUTION
# ============================================================================

print("\n" + "="*80)
print("ATO LABEL DISTRIBUTION")
print("="*80)

ato_count = sum(1 for row in data if row['ATO'] == '1')
legit_count = len(data) - ato_count

print("\nLegitimate (ATO=0): {} ({:.2f}%)".format(legit_count, legit_count/len(data)*100))
print("ATO Cases (ATO=1): {} ({:.2f}%)".format(ato_count, ato_count/len(data)*100))
print("Total: {}".format(len(data)))

# ============================================================================
# 3. NUMERIC FEATURES STATISTICS
# ============================================================================

print("\n" + "="*80)
print("NUMERIC FEATURES BY ATO LABEL")
print("="*80)

numeric_features = [
    'failed_login_attempts_24h', 'unusual_location', 'device_change',
    'velocity_logins_per_hour', 'time_since_last_login_hours', 'login_hour'
]

for feature in numeric_features:
    ato_values = [float(row[feature]) for row in data if row['ATO'] == '1']
    legit_values = [float(row[feature]) for row in data if row['ATO'] == '0']
    
    print("\n{}:".format(feature))
    print("  Legitimate - Mean: {:.2f}, Min: {:.0f}, Max: {:.0f}".format(
        statistics.mean(legit_values), min(legit_values), max(legit_values)))
    print("  ATO Cases  - Mean: {:.2f}, Min: {:.0f}, Max: {:.0f}".format(
        statistics.mean(ato_values), min(ato_values), max(ato_values)))

# ============================================================================
# 4. CATEGORICAL FEATURES
# ============================================================================

print("\n" + "="*80)
print("CATEGORICAL FEATURES DISTRIBUTION")
print("="*80)

categorical_features = ['device_type', 'browser', 'operating_system', 'location_country']

for feature in categorical_features:
    print("\n{}:".format(feature))
    
    all_values = defaultdict(int)
    ato_values = defaultdict(int)
    
    for row in data:
        all_values[row[feature]] += 1
        if row['ATO'] == '1':
            ato_values[row[feature]] += 1
    
    for value in sorted(all_values.keys()):
        total = all_values[value]
        ato = ato_values[value]
        legit = total - ato
        ato_pct = (ato/total*100) if total > 0 else 0
        print("  {}: {} total ({} ATO, {:.1f}% ATO rate)".format(
            value, total, ato, ato_pct))

# ============================================================================
# 5. HEURISTIC RISK SCORING
# ============================================================================

print("\n" + "="*80)
print("HEURISTIC RISK SCORING (0-100)")
print("="*80)

def calc_risk_score(row):
    score = 0
    score += min(int(row['failed_login_attempts_24h']) * 2, 30)
    score += min(int(row['velocity_logins_per_hour']) * 3, 25)
    score += int(row['unusual_location']) * 15
    score += int(row['device_change']) * 15
    login_hour = int(row['login_hour'])
    if login_hour < 6 or login_hour > 22:
        score += 10
    if int(row['time_since_last_login_hours']) < 2:
        score += 5
    return min(score, 100)

risk_scores = [calc_risk_score(row) for row in data]

high_risk_ato = sum(1 for row, score in zip(data, risk_scores) if score >= 50 and row['ATO'] == '1')
high_risk_legit = sum(1 for row, score in zip(data, risk_scores) if score >= 50 and row['ATO'] == '0')
low_risk_ato = sum(1 for row, score in zip(data, risk_scores) if score < 50 and row['ATO'] == '1')
low_risk_legit = sum(1 for row, score in zip(data, risk_scores) if score < 50 and row['ATO'] == '0')

print("\nRisk Score >= 50 (High Risk):")
print("  ATO Cases: {} ({:.1f}% of all ATOs)".format(high_risk_ato, high_risk_ato/ato_count*100))
print("  Legitimate: {} ({:.1f}% of all Legit)".format(high_risk_legit, high_risk_legit/legit_count*100))

print("\nRisk Score < 50 (Low Risk):")
print("  ATO Cases: {} ({:.1f}% of all ATOs)".format(low_risk_ato, low_risk_ato/ato_count*100))
print("  Legitimate: {} ({:.1f}% of all Legit)".format(low_risk_legit, low_risk_legit/legit_count*100))

print("\nAccuracy if threshold = 0.5: {:.2f}%".format(
    ((high_risk_ato + low_risk_legit) / len(data)) * 100))

# ============================================================================
# 6. ATO INDICATORS ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("ATO INDICATORS ANALYSIS")
print("="*80)

print("\nFailed Login Attempts (>= 2):")
high_failures_ato = sum(1 for row in data if int(row['failed_login_attempts_24h']) >= 2 and row['ATO'] == '1')
high_failures_legit = sum(1 for row in data if int(row['failed_login_attempts_24h']) >= 2 and row['ATO'] == '0')
print("  ATO Cases with high failures: {} ({:.1f}%)".format(high_failures_ato, high_failures_ato/ato_count*100))
print("  Legitimate with high failures: {} ({:.1f}%)".format(high_failures_legit, high_failures_legit/legit_count*100))

print("\nVelocity (>= 3 logins/hour):")
high_velocity_ato = sum(1 for row in data if int(row['velocity_logins_per_hour']) >= 3 and row['ATO'] == '1')
high_velocity_legit = sum(1 for row in data if int(row['velocity_logins_per_hour']) >= 3 and row['ATO'] == '0')
print("  ATO Cases with high velocity: {} ({:.1f}%)".format(high_velocity_ato, high_velocity_ato/ato_count*100))
print("  Legitimate with high velocity: {} ({:.1f}%)".format(high_velocity_legit, high_velocity_legit/legit_count*100))

print("\nUnusual Location (flag = 1):")
unusual_loc_ato = sum(1 for row in data if row['unusual_location'] == '1' and row['ATO'] == '1')
unusual_loc_legit = sum(1 for row in data if row['unusual_location'] == '1' and row['ATO'] == '0')
print("  ATO Cases with unusual location: {} ({:.1f}%)".format(unusual_loc_ato, unusual_loc_ato/ato_count*100))
print("  Legitimate with unusual location: {} ({:.1f}%)".format(unusual_loc_legit, unusual_loc_legit/legit_count*100))

print("\nDevice Change (flag = 1):")
device_change_ato = sum(1 for row in data if row['device_change'] == '1' and row['ATO'] == '1')
device_change_legit = sum(1 for row in data if row['device_change'] == '1' and row['ATO'] == '0')
print("  ATO Cases with device change: {} ({:.1f}%)".format(device_change_ato, device_change_ato/ato_count*100))
print("  Legitimate with device change: {} ({:.1f}%)".format(device_change_legit, device_change_legit/legit_count*100))

print("\nOff-Hour Login (hour < 6 or > 22):")
off_hour_ato = sum(1 for row in data if (int(row['login_hour']) < 6 or int(row['login_hour']) > 22) and row['ATO'] == '1')
off_hour_legit = sum(1 for row in data if (int(row['login_hour']) < 6 or int(row['login_hour']) > 22) and row['ATO'] == '0')
print("  ATO Cases with off-hour login: {} ({:.1f}%)".format(off_hour_ato, off_hour_ato/ato_count*100))
print("  Legitimate with off-hour login: {} ({:.1f}%)".format(off_hour_legit, off_hour_legit/legit_count*100))

# ============================================================================
# 7. SAMPLE RECORDS COMPARISON
# ============================================================================

print("\n" + "="*80)
print("SAMPLE COMPARISON: HIGH-RISK ATO vs NORMAL LEGITIMATE")
print("="*80)

# Find a high-risk ATO case
high_risk_ato_sample = None
for row, score in zip(data, risk_scores):
    if row['ATO'] == '1' and score >= 70:
        high_risk_ato_sample = row
        break

# Find a normal legitimate case
normal_legit_sample = None
for row, score in zip(data, risk_scores):
    if row['ATO'] == '0' and score < 30:
        normal_legit_sample = row
        break

if high_risk_ato_sample:
    print("\nHIGH-RISK ATO CASE:")
    for key in ['login_id', 'username', 'device_type', 'browser', 'location_city', 
                'login_hour', 'failed_login_attempts_24h', 'velocity_logins_per_hour', 
                'unusual_location', 'device_change', 'time_since_last_login_hours']:
        print("  {}: {}".format(key, high_risk_ato_sample[key]))

if normal_legit_sample:
    print("\nNORMAL LEGITIMATE LOGIN:")
    for key in ['login_id', 'username', 'device_type', 'browser', 'location_city', 
                'login_hour', 'failed_login_attempts_24h', 'velocity_logins_per_hour', 
                'unusual_location', 'device_change', 'time_since_last_login_hours']:
        print("  {}: {}".format(key, normal_legit_sample[key]))

# ============================================================================
# 8. EMAIL VERIFICATION STATUS
# ============================================================================

print("\n" + "="*80)
print("EMAIL VERIFICATION STATUS")
print("="*80)

verified_ato = sum(1 for row in data if row['email_verified'] == '1' and row['ATO'] == '1')
verified_legit = sum(1 for row in data if row['email_verified'] == '1' and row['ATO'] == '0')

print("\nEmail Verified (=1):")
print("  ATO Cases: {} ({:.1f}%)".format(verified_ato, verified_ato/ato_count*100))
print("  Legitimate: {} ({:.1f}%)".format(verified_legit, verified_legit/legit_count*100))

# ============================================================================
# 9. ACCOUNT AGE ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("ACCOUNT AGE ANALYSIS")
print("="*80)

ato_ages = [int(row['account_age_days']) for row in data if row['ATO'] == '1']
legit_ages = [int(row['account_age_days']) for row in data if row['ATO'] == '0']

print("\nAccount Age (days):")
print("  ATO Cases     - Mean: {:.0f}, Min: {}, Max: {}".format(
    statistics.mean(ato_ages), min(ato_ages), max(ato_ages)))
print("  Legitimate    - Mean: {:.0f}, Min: {}, Max: {}".format(
    statistics.mean(legit_ages), min(legit_ages), max(legit_ages)))

new_accounts_ato = sum(1 for row in data if int(row['account_age_days']) < 90 and row['ATO'] == '1')
new_accounts_legit = sum(1 for row in data if int(row['account_age_days']) < 90 and row['ATO'] == '0')

print("\nNew Accounts (< 90 days):")
print("  ATO Cases: {} ({:.1f}%)".format(new_accounts_ato, new_accounts_ato/ato_count*100))
print("  Legitimate: {} ({:.1f}%)".format(new_accounts_legit, new_accounts_legit/legit_count*100))

# ============================================================================
# 10. SUMMARY & RECOMMENDATIONS
# ============================================================================

print("\n" + "="*80)
print("SUMMARY & KEY INSIGHTS")
print("="*80)

print("""
DATASET OVERVIEW:
  - Total records: 1000
  - ATO cases: 223 (22.3%)
  - Legitimate: 777 (77.7%)

TOP ATO INDICATORS (Most discriminative):
  1. Failed login attempts (>= 2): {:.1f}% of ATOs vs {:.1f}% of legitimate
  2. Login velocity (>= 3/hour): {:.1f}% of ATOs vs {:.1f}% of legitimate  
  3. Unusual location: {:.1f}% of ATOs vs {:.1f}% of legitimate
  4. Device change: {:.1f}% of ATOs vs {:.1f}% of legitimate
  5. Off-hour login: {:.1f}% of ATOs vs {:.1f}% of legitimate

HEURISTIC MODEL PERFORMANCE:
  - Simple risk score (threshold 50): {:.2f}% accuracy
  - Correctly identified: {} out of {} ATOs
  - False positive rate: {:.2f}%

RECOMMENDATIONS FOR PRODUCTION:
  1. Combine heuristic scoring with ML models
  2. Use ensemble approach (Logistic Regression + Random Forest + XGBoost)
  3. Implement real-time risk scoring
  4. Consider MFA for high-risk scenarios
  5. Monitor and retrain models regularly
  6. Implement feedback loop to improve signals
  7. Consider geographic velocity checks
  8. Add device fingerprinting
  9. Implement rate limiting on failed attempts
  10. Use behavioral biometrics for additional signals
""".format(
    high_failures_ato/ato_count*100, high_failures_legit/legit_count*100,
    high_velocity_ato/ato_count*100, high_velocity_legit/legit_count*100,
    unusual_loc_ato/ato_count*100, unusual_loc_legit/legit_count*100,
    device_change_ato/ato_count*100, device_change_legit/legit_count*100,
    off_hour_ato/ato_count*100, off_hour_legit/legit_count*100,
    ((high_risk_ato + low_risk_legit) / len(data)) * 100,
    high_risk_ato, ato_count,
    high_risk_legit / legit_count * 100
))

print("="*80)
print("Analysis complete!")
print("="*80 + "\n")
