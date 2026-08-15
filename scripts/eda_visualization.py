import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    print("--- Starting Week 3: EDA & Visualizations ---")
    
    # 1. Load Cleaned Dataset
    input_path = "data/logistics_data_cleaned.csv"
    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}. Please run data_preprocessing.py first.")
        return

    df = pd.read_csv(input_path)
    os.makedirs("report/figures", exist_ok=True)
    
    # Set styling
    sns.set_theme(style="whitegrid")

    # ---------------------------------------------------------
    # Chart 1: Distribution of Actual Delivery Time
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 4))
    sns.histplot(df['Actual_Time_Min'], kde=True, color='#1f77b4', bins=30)
    plt.title("Distribution of Actual Delivery Time (Minutes)", fontsize=12)
    plt.xlabel("Delivery Time (Min)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("report/figures/time_distribution.png", dpi=300)
    plt.close()
    print("Saved: report/figures/time_distribution.png")

    # ---------------------------------------------------------
    # Chart 2: Distance vs Actual Time by Traffic Level
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df, 
        x='Distance_KM', 
        y='Actual_Time_Min', 
        hue='Traffic_Level', 
        palette='Set2', 
        s=70, 
        alpha=0.8
    )
    plt.title("Delivery Time vs. Distance Segmented by Traffic Level", fontsize=12)
    plt.xlabel("Distance (KM)")
    plt.ylabel("Actual Time (Minutes)")
    plt.tight_layout()
    plt.savefig("report/figures/distance_vs_time_traffic.png", dpi=300)
    plt.close()
    print("Saved: report/figures/distance_vs_time_traffic.png")

    # ---------------------------------------------------------
    # Chart 3: Delivery Time by Traffic Congestion (Boxplot)
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x='Traffic_Level', y='Actual_Time_Min', palette='Pastel1', order=['Low', 'Medium', 'High'])
    plt.title("Delivery Time Impact Across Traffic Congestion Levels", fontsize=12)
    plt.xlabel("Traffic Level")
    plt.ylabel("Actual Time (Minutes)")
    plt.tight_layout()
    plt.savefig("report/figures/traffic_time_boxplot.png", dpi=300)
    plt.close()
    print("Saved: report/figures/traffic_time_boxplot.png")

    # ---------------------------------------------------------
    # Chart 4: Correlation Matrix Heatmap
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 5))
    numeric_cols = df.select_dtypes(include=['float64', 'int64'])
    sns.heatmap(numeric_cols.corr(), annot=True, cmap="Blues", fmt=".2f", linewidths=0.5)
    plt.title("Feature Correlation Matrix", fontsize=12)
    plt.tight_layout()
    plt.savefig("report/figures/correlation_heatmap.png", dpi=300)
    plt.close()
    print("Saved: report/figures/correlation_heatmap.png")

    print("✅ Week 3 EDA Complete! All charts saved in 'report/figures/'.")

if __name__ == "__main__":
    run_eda()