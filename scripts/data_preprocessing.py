import os
import pandas as pd
import numpy as np

def run_preprocessing():
    print("--- Starting Week 2: Data Preprocessing Pipeline ---")
    
    # Define relative paths
    input_path = "data/logistics_data.csv"
    output_path = "data/logistics_data_cleaned.csv"
    
    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}. Please place your CSV file in the 'data' folder.")
        return

    # 1. Load Data
    df = pd.read_csv(input_path)
    print(f"Dataset loaded successfully with shape: {df.shape}")

    # 2. Clean Column Names (strip whitespace)
    df.columns = df.columns.str.strip()
    print(f"Cleaned columns: {list(df.columns)}")

    # 3. Handle Missing Values
    # Impute numerical columns with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"Imputed missing values in '{col}' with median: {median_val}")

    # Impute categorical columns with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"Imputed missing values in '{col}' with mode: {mode_val}")

    # 4. Save Cleaned Dataset
    df.to_csv(output_path, index=False)
    print(f"✅ Preprocessing Complete! Cleaned data saved to: {output_path}")

if __name__ == "__main__":
    run_preprocessing()