#!/usr/bin/env python3
"""
Account Takeover (ATO) Detection - Sample Dataset Generator
Simple version without external dependencies - generates CSV directly
"""

import csv
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
random.seed(42)

def generate_ato_dataset_csv(filename="ato_detection_sample.csv", n_samples=1000):
    """Generate ATO dataset and write to CSV"""
    
    base_date = datetime.now() - timedelta(days=30)
    
    # Common values for realistic data
    device_types = ['mobile', 'desktop', 'tablet']
    browsers = ['Chrome', 'Firefox', 'Safari', 'Edge', 'Opera']
    operating_systems = ['iOS', 'Android', 'Windows', 'macOS', 'Linux']
    cities = ['New York', 'Los Angeles', 'Chicago', 'London', 'Tokyo', 'Berlin', 'Toronto', 'Sydney']
    countries = ['USA', 'USA', 'USA', 'UK', 'Japan', 'Germany', 'Canada', 'Australia']
    
    # Field names
    fieldnames = [
        'login_id', 'user_id', 'username', 'email', 'login_timestamp',
        'device_type', 'device_id', 'ip_address', 'browser', 'operating_system',
        'location_city', 'location_country', 'login_hour',
        'time_since_last_login_hours', 'number_of_logins_24h', 'failed_login_attempts_24h',
        'unusual_location', 'device_change', 'velocity_logins_per_hour',
        'email_verified', 'account_age_days', 'ATO'
    ]
    
    # Write CSV
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        ato_count = 0
        legit_count = 0
        
        for i in range(n_samples):
            # Generate base user info
            user_id = "USR{:06d}".format(i)
            username = "user_{}".format(random.randint(1000, 9999))
            email = "{}@example.com".format(username)
            login_id = "LOGIN{:08d}".format(i)
            
            # Determine if this is ATO or legitimate (20% ATO rate)
            is_ato = random.random() < 0.2
            
            # Generate features based on ATO likelihood
            if is_ato:
                # ATO characteristics
                login_hour = random.randint(0, 23)
                device_type = random.choice(device_types)
                unusual_location = 1
                device_change = random.choice([1, 1, 0])
                velocity = random.randint(3, 10)
                failed_attempts = random.randint(2, 15)
                time_since_last_login = random.randint(1, 48)
                ato_count += 1
            else:
                # Legitimate characteristics
                login_hour = random.randint(6, 22)
                device_type = 'mobile' if random.random() < 0.6 else random.choice(['desktop', 'tablet'])
                unusual_location = 0
                device_change = random.choice([0, 0, 0, 1])
                velocity = random.randint(0, 2)
                failed_attempts = random.randint(0, 2)
                time_since_last_login = random.randint(24, 168)
                legit_count += 1
            
            # Generate device and location info
            device_id = "DEV{:06d}".format(random.randint(100000, 999999))
            ip_address = "{}.{}.{}.{}".format(
                random.randint(1, 255), random.randint(0, 255),
                random.randint(0, 255), random.randint(1, 255)
            )
            browser = random.choice(browsers)
            os = random.choice(operating_systems)
            
            # Location info
            location_idx = random.randint(0, len(cities) - 1)
            city = cities[location_idx]
            country = countries[location_idx]
            
            # Additional profile features
            logins_24h = velocity + random.randint(0, 5)
            email_verified = 1 if random.random() < 0.95 else 0
            account_age = random.randint(30, 1825)
            
            # Generate timestamp
            timestamp = base_date + timedelta(hours=random.randint(0, 720))
            
            row = {
                'login_id': login_id,
                'user_id': user_id,
                'username': username,
                'email': email,
                'login_timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'device_type': device_type,
                'device_id': device_id,
                'ip_address': ip_address,
                'browser': browser,
                'operating_system': os,
                'location_city': city,
                'location_country': country,
                'login_hour': login_hour,
                'time_since_last_login_hours': time_since_last_login,
                'number_of_logins_24h': logins_24h,
                'failed_login_attempts_24h': failed_attempts,
                'unusual_location': unusual_location,
                'device_change': device_change,
                'velocity_logins_per_hour': velocity,
                'email_verified': email_verified,
                'account_age_days': account_age,
                'ATO': 1 if is_ato else 0
            }
            
            writer.writerow(row)
    
    print("Dataset saved to: {}".format(filename))
    print("Total samples: {}".format(n_samples))
    print("ATO cases: {} ({:.2f}%)".format(ato_count, ato_count / n_samples * 100))
    print("Legitimate logins: {} ({:.2f}%)".format(legit_count, legit_count / n_samples * 100))


def display_sample_rows(filename="ato_detection_sample.csv", num_rows=5):
    """Display first few rows of the CSV"""
    print("\n" + "="*80)
    print("First {} rows from dataset:".format(num_rows))
    print("="*80)
    
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= num_rows:
                break
            print("\nRow {}:".format(i + 1))
            for key, value in row.items():
                print("  {}: {}".format(key, value))


if __name__ == "__main__":
    print("Generating ATO detection sample dataset...\n")
    generate_ato_dataset_csv(n_samples=1000)
    display_sample_rows(num_rows=3)
    
    print("\n" + "="*80)
    print("FEATURE DESCRIPTIONS:")
    print("="*80)
    features = {
        'login_id': 'Unique identifier for each login event',
        'user_id': 'Unique user identifier',
        'username': 'User account name',
        'email': 'User email address',
        'login_timestamp': 'When the login occurred',
        'device_type': 'Type of device (mobile, desktop, tablet)',
        'device_id': 'Unique device identifier',
        'ip_address': 'IP address of login',
        'browser': 'Browser used for login',
        'operating_system': 'OS of device',
        'location_city': 'City of login origin',
        'location_country': 'Country of login origin',
        'login_hour': 'Hour of day (0-23)',
        'time_since_last_login_hours': 'Hours since previous login',
        'number_of_logins_24h': 'Number of logins in past 24 hours',
        'failed_login_attempts_24h': 'Failed login attempts in 24h',
        'unusual_location': 'Binary flag for unusual location (0=normal, 1=unusual)',
        'device_change': 'Binary flag for device change (0=same, 1=different)',
        'velocity_logins_per_hour': 'Number of logins within 1 hour',
        'email_verified': 'Binary flag (0=not verified, 1=verified)',
        'account_age_days': 'Days since account creation',
        'ATO': 'LABEL: Binary flag (0=Legitimate, 1=Account Takeover)'
    }
    
    for feature, description in features.items():
        print("  {}: {}".format(feature, description))
    
    print("\n" + "="*80)
    print("ATO INDICATORS (what makes a login look suspicious):")
    print("="*80)
    print("  - High failed_login_attempts_24h")
    print("  - High velocity_logins_per_hour (multiple logins quickly)")
    print("  - unusual_location = 1")
    print("  - device_change = 1")
    print("  - login_hour outside normal business hours")
    print("  - time_since_last_login_hours is very short")
