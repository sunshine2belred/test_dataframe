#!/usr/bin/env python3
"""
Display top 100 rows from ATO dataset
"""

import csv
import sys

filename = 'ato_detection_sample.csv'

with open(filename, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print("\n" + "="*150)
print("ATO DETECTION DATASET - TOP 100 ROWS")
print("="*150)

# Display as formatted table
headers = ['#', 'login_id', 'username', 'device_type', 'location', 'hour', 'fail', 'vel', 'unusual', 'dev_ch', 'time_hrs', 'ATO']
print("{:<4} {:<18} {:<15} {:<10} {:<20} {:<5} {:<5} {:<5} {:<5} {:<5} {:<8} {:<5}".format(*headers))
print("-"*150)

for idx, row in enumerate(rows[:100], 1):
    loc = "{},{}".format(row['location_city'][:3], row['location_country'][:2])
    ato_badge = "ATO" if row['ATO'] == '1' else "OK"
    
    print("{:<4} {:<18} {:<15} {:<10} {:<20} {:<5} {:<5} {:<5} {:<5} {:<5} {:<8} {:<5}".format(
        idx,
        row['login_id'],
        row['username'][:15],
        row['device_type'],
        loc,
        row['login_hour'],
        row['failed_login_attempts_24h'],
        row['velocity_logins_per_hour'],
        row['unusual_location'],
        row['device_change'],
        row['time_since_last_login_hours'],
        ato_badge
    ))

print("\n" + "="*150)
print(f"Displayed 100 out of {len(rows)} total records")
print("\nLegend:")
print("  fail: failed_login_attempts_24h")
print("  vel: velocity_logins_per_hour")
print("  unusual: unusual_location flag")
print("  dev_ch: device_change flag")
print("  time_hrs: time_since_last_login_hours")
print("  ATO: Label (ATO=attack, OK=legitimate)")
print("="*150 + "\n")
