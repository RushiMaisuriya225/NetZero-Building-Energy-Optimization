import requests
import pandas as pd
import numpy as np

def fetch_chennai_2025_data():
    print("[SYSTEM] Initializing API connection to Open-Meteo Historical Archive...")
    
    # Coordinates for Chennai, India
    lat = 13.0827
    lon = 80.2707
    
    # API endpoint and parameters for the full year of 2025
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
        "hourly": "temperature_2m,direct_normal_irradiance,wind_speed_10m",
        "timezone": "Asia/Kolkata"
    }
    
    # Fetch data
    response = requests.get(url, params=params)
    
    if response.status_code == 200:
        data = response.json()
        print("[SYSTEM] Data fetched successfully. Constructing Digital Twin dataset...")
        
        # Extract hourly data
        hourly_data = data['hourly']
        
        # Create a Pandas DataFrame
        df = pd.DataFrame({
            'time': pd.to_datetime(hourly_data['time']),
            'temperature': hourly_data['temperature_2m'],
            'solar_irradiance': hourly_data['direct_normal_irradiance'], # W/m^2
            'wind_speed': hourly_data['wind_speed_10m'] # km/h
        })
        
        # Forward fill any rare missing API data points to prevent NaN errors
        df.ffill(inplace=True)
        
        # Extract hour of the day for Time-of-Day (ToD) Tariff logic
        df['hour'] = df['time'].dt.hour
        
        # --- Commercial Time-of-Day (ToD) Tariff Logic (INR/kWh) ---
        # Adjust these values based on exact TANGEDCO commercial rates if needed
        conditions = [
            (df['hour'] >= 0) & (df['hour'] < 6),   # Night / Off-Peak
            (df['hour'] >= 6) & (df['hour'] < 18),  # Day / Standard
            (df['hour'] >= 18) & (df['hour'] < 22), # Evening / Peak Demand
            (df['hour'] >= 22) & (df['hour'] <= 23) # Late Night / Standard
        ]
        
        tariffs = [7.60, 8.00, 9.60, 8.00] 
        df['tariff'] = np.select(conditions, tariffs, default=8.00)
        
        # Save to CSV
        output_filename = "building_data.csv"
        df.to_csv(output_filename, index=False)
        
        print(f"[SUCCESS] 2025 Dataset generated with {len(df)} hourly records.")
        print(f"[SUCCESS] Saved to {output_filename}. Ready for AI training and simulation.")
        
    else:
        print(f"[ERROR] Failed to fetch data. API Status Code: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    fetch_chennai_2025_data()