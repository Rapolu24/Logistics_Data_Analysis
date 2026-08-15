import os
import numpy as np
import pandas as pd

# Ensure data folder exists
os.makedirs("data", exist_ok=True)

# Set random seed for reproducible data
np.random.seed(42)
n_samples = 500

# Generate realistic logistics features
delivery_ids = [f"DEL_{1000 + i}" for i in range(n_samples)]
latitudes = np.round(np.random.uniform(17.30, 17.55, n_samples), 6)  # Geographic coordinates
longitudes = np.round(np.random.uniform(78.30, 78.60, n_samples), 6)
distance_km = np.round(np.random.uniform(2.0, 45.0, n_samples), 2)
package_weight_kg = np.round(np.random.uniform(0.5, 30.0, n_samples), 2)
traffic_levels = np.random.choice(["Low", "Medium", "High"], size=n_samples, p=[0.3, 0.5, 0.2])

# Calculate realistic delivery time in minutes:
# Base time (10 min) + distance factor + weight factor + traffic penalty + random noise
traffic_multiplier = np.vectorize(lambda x: 1.0 if x == "Low" else (1.3 if x == "Medium" else 1.8))(traffic_levels)
actual_time_min = np.round(
    (10 + (distance_km * 2.2) + (package_weight_kg * 0.4)) * traffic_multiplier + np.random.normal(0, 5, n_samples),
    2
)
actual_time_min = np.clip(actual_time_min, 15, None)  # Ensure positive reasonable times

# Create DataFrame
df = pd.DataFrame({
    'Delivery_ID': delivery_ids,
    'Latitude': latitudes,
    'Longitude': longitudes,
    'Distance_KM': distance_km,
    'Package_Weight_KG': package_weight_kg,
    'Traffic_Level': traffic_levels,
    'Actual_Time_Min': actual_time_min
})

# Save to data/logistics_data.csv
output_path = "data/logistics_data.csv"
df.to_csv(output_path, index=False)
print(f"✅ Generated dataset successfully! Saved to '{output_path}' with {len(df)} rows.")