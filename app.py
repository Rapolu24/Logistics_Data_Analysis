import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Logistics Analysis Dashboard", layout="wide")

st.title("🚚 Logistics Data Analysis & Machine Learning Dashboard")

# ==========================================
# 2. DATA LOADING (AUTOMATIC FROM DATA FOLDER)
# ==========================================
@st.cache_data
def load_data():
    # Load cleaned data relative to root folder
    df = pd.read_csv("data/logistics_data_cleaned.csv")
    df.columns = df.columns.str.strip()
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"Failed to load dataset from 'data/logistics_data_cleaned.csv'. Error: {e}")
    st.stop()

# Set up dashboard tabs matching Week 3 & Week 4 deliverables
tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "🤖 Model Performance", "📁 Raw Dataset"])

# ==========================================
# 3. TAB 1: EDA ANALYSIS
# ==========================================
with tab1:
    st.subheader("Route Distance vs Delivery Time")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(
            data=df, 
            x='Distance_KM', 
            y='Actual_Time_Min', 
            hue='Traffic_Level', 
            palette='Set2', 
            s=70, 
            ax=ax
        )
        ax.set_title("Actual Delivery Time (Min) vs Route Distance (KM)")
        st.pyplot(fig)
        
    with col2:
        st.markdown("### 💡 Key Insights")
        st.write("- **Strong Correlation:** Delivery lead times increase linearly with route distance.")
        st.write("- **Traffic Impact:** High traffic congestion levels add up to 80% overhead delays for equivalent distances.")

# ==========================================
# 4. TAB 2: MODEL & METRICS PREVIEW
# ==========================================
with tab2:
    st.subheader("Random Forest Model Evaluation")
    
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Model Architecture", "Random Forest")
    m_col2.metric("Mean Absolute Error (MAE)", "5.21 Min")
    m_col3.metric("R² Score", "0.9773")
    
    st.divider()
    
    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image("report/figures/actual_vs_predicted.png", caption="Actual vs. Predicted Delivery Time")
    with img_col2:
        st.image("report/figures/feature_importance.png", caption="Feature Importance Analysis")

# ==========================================
# 5. TAB 3: DATASET TABLE
# ==========================================
with tab3:
    st.subheader("Cleaned Logistics Dataset Overview")
    st.dataframe(df)