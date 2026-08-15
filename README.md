# 🚚 Last-Mile Logistics Data Analysis & ML Dashboard

An end-to-end Data Science and Machine Learning project designed to analyze last-mile e-commerce logistics, visualize operational bottlenecks, and predict delivery transit times using a Random Forest Regressor.

---

## 📌 Project Overview
- **Week 1:** Strategic Planning & KPI Definition (Lead Time, Distance Efficiency, Payload Capacity).
- **Week 2:** Data Collection Simulation, Preprocessing, and Median/Mode Imputation.
- **Week 3:** Advanced Exploratory Data Analysis (EDA) & Data Visualization.
- **Week 4:** Predictive Modeling using **Random Forest Regressor** ($R^2 \approx 0.9773$) & Optimization Recommendations.

---

## 🛠️ Project Structure
```text
Logistics_Data_Analysis/
├── data/
│   ├── logistics_data.csv          # Raw generated dataset
│   └── logistics_data_cleaned.csv  # Preprocessed dataset
├── report/
│   ├── figures/                    # Saved EDA & Model evaluation plots
│   ├── Strategic_Planning.docx     # Week 1 Deliverable
│   ├── Preprocessing_Report.docx   # Week 2 Deliverable
│   ├── EDA_Report.docx             # Week 3 Deliverable
│   └── Predictive_Modeling.docx    # Week 4 Deliverable
├── scripts/
│   ├── generate_data.py            # Dataset generator
│   ├── data_preprocessing.py       # Data cleaning pipeline
│   ├── eda_visualization.py        # Chart generation module
│   └── predictive_modeling.py      # ML training and evaluation
├── app.py                          # Streamlit interactive dashboard
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation