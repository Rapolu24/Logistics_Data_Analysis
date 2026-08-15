import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_predictive_modeling():
    print("--- Starting Week 4: Predictive Modeling & Optimization ---")
    
    # 1. Load Cleaned Dataset
    input_path = "data/logistics_data_cleaned.csv"
    if not os.path.exists(input_path):
        print(f"Error: Could not find {input_path}. Please run data_preprocessing.py first.")
        return

    df = pd.read_csv(input_path)
    os.makedirs("report/figures", exist_ok=True)

    # 2. Feature Engineering & One-Hot Encoding
    # Convert Traffic_Level categorical column into numeric indicator columns
    df_encoded = pd.get_dummies(df, columns=['Traffic_Level'], drop_first=True)

    # Define Feature Matrix (X) and Target Variable (y)
    feature_cols = [col for col in df_encoded.columns if col not in ['Delivery_ID', 'Actual_Time_Min']]
    X = df_encoded[feature_cols]
    y = df_encoded['Actual_Time_Min']

    # 3. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Model Training (Random Forest Regressor)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 5. Predictions & Evaluation Metrics
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n================ MODEL EVALUATION RESULTS ================")
    print(f"Mean Absolute Error (MAE):     {mae:.2f} Minutes")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} Minutes")
    print(f"R-squared (R²) Score:           {r2:.4f}")
    print("==========================================================\n")

    # 6. Evaluation Chart: Actual vs Predicted Delivery Times
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.7, color='#1f77b4', edgecolors='k')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label="Ideal 1:1 Line")
    plt.title("Actual vs. Predicted Delivery Time (Minutes)", fontsize=12)
    plt.xlabel("Actual Time (Min)")
    plt.ylabel("Predicted Time (Min)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("report/figures/actual_vs_predicted.png", dpi=300)
    plt.close()
    print("Saved: report/figures/actual_vs_predicted.png")

    # 7. Feature Importance Analysis
    importances = model.feature_importances_
    plt.figure(figsize=(8, 4))
    sns.barplot(x=importances, y=feature_cols, palette="Blues_r")
    plt.title("Random Forest Feature Importance", fontsize=12)
    plt.xlabel("Relative Importance Score")
    plt.tight_layout()
    plt.savefig("report/figures/feature_importance.png", dpi=300)
    plt.close()
    print("Saved: report/figures/feature_importance.png")

    print("✅ Week 4 Modeling Complete! Evaluation figures saved.")

if __name__ == "__main__":
    run_predictive_modeling()