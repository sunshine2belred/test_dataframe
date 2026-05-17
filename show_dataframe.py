#!/usr/bin/env python3
"""
Display ATO Dataset as DataFrame
Shows the sample data in a formatted table view
"""

import csv

# Load data
filename = 'ato_detection_sample.csv'
with open(filename, 'r') as f:
    reader = csv.DictReader(f)
    data = list(reader)

print("\n" + "="*120)
print("ACCOUNT TAKEOVER (ATO) DETECTION - SAMPLE DATAFRAME")
print("="*120)

print("\nDataFrame shape: ({}, {})".format(len(data), len(data[0]) if data else 0))
print("\nDisplaying first 10 records:\n")

# Display as formatted table
print("{:<10} {:<15} {:<12} {:<8} {:<12} {:<8} {:<8} {:<8} {:<8} {:<8} {:<8} {:<5}".format(
    "login_id", "username", "device_type", "browser", "location", "hr", "fail", "vel", "unusual", "dev_ch", "time_hrs", "ATO"))
print("-" * 120)

for idx, row in enumerate(data[:10]):
    loc = "{},{}".format(row['location_city'][:3], row['location_country'][:2])
    print("{:<10} {:<15} {:<12} {:<8} {:<12} {:<8} {:<8} {:<8} {:<8} {:<8} {:<8} {:<5}".format(
        row['login_id'],
        row['username'][:15],
        row['device_type'],
        row['browser'][:8],
        loc,
        row['login_hour'],
        row['failed_login_attempts_24h'],
        row['velocity_logins_per_hour'],
        row['unusual_location'],
        row['device_change'],
        row['time_since_last_login_hours'],
        row['ATO']
    ))

print("\n" + "="*120)
print("FULL COLUMN VIEW - First 5 Records")
print("="*120)

columns_to_show = [
    'login_id', 'username', 'email', 'device_type', 'browser', 'operating_system',
    'location_city', 'location_country', 'login_hour', 'failed_login_attempts_24h',
    'unusual_location', 'device_change', 'velocity_logins_per_hour', 
    'time_since_last_login_hours', 'ATO'
]

for idx, row in enumerate(data[:5]):
    print("\n[Record {}]".format(idx + 1))
    for col in columns_to_show:
        print("  {:<35} : {}".format(col, row[col]))

print("\n" + "="*120)
print("DATA TYPES")
print("="*120)

if data:
    first_row = data[0]
    for key in first_row.keys():
        # Try to infer type
        val = first_row[key]
        try:
            int(val)
            dtype = 'int64'
        except:
            try:
                float(val)
                dtype = 'float64'
            except:
                if val in ['0', '1']:
                    dtype = 'int64/binary'
                else:
                    dtype = 'object'
        print("  {:<35} : {}".format(key, dtype))

print("\n" + "="*120)
print("SUMMARY STATISTICS")
print("="*120)

numeric_cols = ['login_hour', 'failed_login_attempts_24h', 'unusual_location', 
                'device_change', 'velocity_logins_per_hour', 'time_since_last_login_hours',
                'email_verified', 'account_age_days']

for col in numeric_cols:
    values = [int(row[col]) for row in data]
    print("\n{}:".format(col))
    print("  count: {}".format(len(values)))
    print("  mean:  {:.2f}".format(sum(values)/len(values)))
    print("  min:   {}".format(min(values)))
    print("  max:   {}".format(max(values)))
    if len(values) > 1:
        mean = sum(values)/len(values)
        variance = sum((x - mean)**2 for x in values) / len(values)
        std = variance ** 0.5
        print("  std:   {:.2f}".format(std))

print("\n" + "="*120)
print("SAMPLE ATO CASES (Label = 1)")
print("="*120)

ato_cases = [row for row in data if row['ATO'] == '1']
print("\nTotal ATO cases: {}\n".format(len(ato_cases)))

print("First 3 ATO cases:")
for idx, row in enumerate(ato_cases[:3]):
    print("\n[ATO Case {}]".format(idx + 1))
    for col in columns_to_show:
        print("  {:<35} : {}".format(col, row[col]))

print("\n" + "="*120)
print("SAMPLE LEGITIMATE CASES (Label = 0)")
print("="*120)

legit_cases = [row for row in data if row['ATO'] == '0']
print("\nTotal legitimate cases: {}\n".format(len(legit_cases)))

print("First 3 legitimate cases:")
for idx, row in enumerate(legit_cases[:3]):
    print("\n[Legitimate Case {}]".format(idx + 1))
    for col in columns_to_show:
        print("  {:<35} : {}".format(col, row[col]))

print("\n" + "="*120)
print("COLUMN DESCRIPTIONS")
print("="*120)

descriptions = {
    'login_id': 'Unique identifier for each login event',
    'user_id': 'Unique user identifier',
    'username': 'User account name',
    'email': 'User email address',
    'login_timestamp': 'When the login occurred (YYYY-MM-DD HH:MM:SS)',
    'device_type': 'Type of device: mobile, desktop, tablet',
    'device_id': 'Unique device identifier',
    'ip_address': 'IP address of login origin',
    'browser': 'Browser used: Chrome, Firefox, Safari, Edge, Opera',
    'operating_system': 'OS: iOS, Android, Windows, macOS, Linux',
    'location_city': 'City of login origin',
    'location_country': 'Country of login origin',
    'login_hour': 'Hour of day (0-23) when login occurred',
    'time_since_last_login_hours': 'Hours since previous login (24-168 for legit, 1-48 for ATO)',
    'number_of_logins_24h': 'Count of logins in past 24 hours',
    'failed_login_attempts_24h': 'Count of failed login attempts in 24h (0-2 legit, 2-15 ATO)',
    'unusual_location': 'Binary flag: 1=unusual location, 0=normal',
    'device_change': 'Binary flag: 1=different device, 0=same device',
    'velocity_logins_per_hour': 'Count of rapid consecutive logins (0-2 legit, 3-10 ATO)',
    'email_verified': 'Binary flag: 1=verified, 0=not verified',
    'account_age_days': 'Days since account creation (30-1825)',
    'ATO': 'LABEL: Binary classification 0=Legitimate, 1=Account Takeover'
}

for col, desc in descriptions.items():
    print("\n{}:".format(col))
    print("  {}".format(desc))

print("\n" + "="*120 + "\n")
