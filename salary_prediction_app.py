import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = "./salary_model.joblib"

st.set_page_config(page_title="💼 Salary Prediction App", layout="wide")

st.title("💼 Salary Prediction App — Train, Visualize & Predict")

with st.expander("ℹ️ About this app", expanded=True):
    st.write(
        """
        This app lets you:
        - 📂 Upload or generate a salary dataset  
        - 🧠 Train a machine learning model (Random Forest Regressor)  
        - 📊 View metrics, line visualizations & feature importance  
        - 💰 Predict salaries live from user input
        """
    )

# -----------------------------
# Sample data generator
# -----------------------------
def generate_sample_data(n=800, random_state=42):
    rng = np.random.RandomState(random_state)
    educ = ["High School", "Bachelor's", "Master's", "PhD"]
    roles = ["Data Analyst", "Data Scientist", "ML Engineer", "Software Engineer", "Product Manager"]
    cities = ["Delhi", "Bengaluru", "Mumbai", "Pune", "Hyderabad", "Chennai"]
    company_sizes = ["Small", "Medium", "Large"]

    rows = []
    for _ in range(n):
        exp = max(0, rng.normal(loc=5, scale=3))
        edu = rng.choice(educ, p=[0.1, 0.55, 0.3, 0.05])
        role = rng.choice(roles)
        city = rng.choice(cities)
        company = rng.choice(company_sizes, p=[0.25, 0.5, 0.25])

        base = 2 + 0.8 * exp
        base += {"High School": -0.5, "Bachelor's": 0, "Master's": 2, "PhD": 4}[edu]
        base += {"Data Analyst": 0, "Data Scientist": 3, "ML Engineer": 3.5, "Software Engineer": 2.5, "Product Manager": 3}[role]
        base += {"Bengaluru": 1, "Delhi": 0.6, "Mumbai": 0.8, "Pune": 0.5, "Hyderabad": 0.4, "Chennai": 0.3}[city]
        base += {"Small": -0.3, "Medium": 0, "Large": 1}[company]
        salary = max(0.5, base + rng.normal(scale=1.2))

        rows.append(
            {
                "Experience": round(float(exp), 2),
                "Education": edu,
                "Role": role,
                "City": city,
                "CompanySize": company,
                "Salary": round(float(salary), 2),
            }
        )
    return pd.DataFrame(rows)

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("📂 Data & Model Controls")

use_sample = st.sidebar.checkbox("Use sample dataset (no upload)", value=True)
uploaded_file = None
if not use_sample:
    uploaded_file = st.sidebar.file_uploader(
        "Upload your CSV (must contain columns: Experience, Education, Role, City, CompanySize, Salary)",
        type=["csv"]
    )

train_button = st.sidebar.button("Train model")
load_button = st.sidebar.button("Load existing model")
save_button = st.sidebar.button("Save current model")

# -----------------------------
# Load dataset
# -----------------------------
if use_sample:
    df = generate_sample_data()
    st.sidebar.success("Sample dataset loaded successfully.")
else:
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("✅ Uploaded dataset loaded.")
        except Exception as e:
            st.sidebar.error(f"Error reading CSV: {e}")
            df = None
    else:
        st.sidebar.info("Upload a dataset or use the sample one.")
        df = None

if df is None:
    st.warning("⚠ Please load or upload a dataset to continue.")
    st.stop()

# -----------------------------
# Data preview
# -----------------------------
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())
st.markdown(f"**Rows:** {df.shape[0]} | **Columns:** {df.shape[1]}")

# -----------------------------
# Visualization section
# -----------------------------
st.subheader("📈 Data Visualizations")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Salary vs Experience**")
    fig, ax = plt.subplots()
    sns.scatterplot(x="Experience", y="Salary", data=df, hue="Education", ax=ax)
    st.pyplot(fig)

with col2:
    st.markdown("**Salary Distribution by Role**")
    fig, ax = plt.subplots()
    sns.boxplot(x="Role", y="Salary", data=df, ax=ax)
    plt.xticks(rotation=30)
    st.pyplot(fig)

# ✅ NEW: Line chart (average salary vs experience by role)
st.markdown("### 📉 Average Salary vs Experience by Role")
avg_salary_by_exp = df.groupby(["Experience", "Role"])["Salary"].mean().reset_index()
fig_line, ax_line = plt.subplots(figsize=(8, 4))
sns.lineplot(data=avg_salary_by_exp, x="Experience", y="Salary", hue="Role", ax=ax_line)
ax_line.set_title("Average Salary vs Experience by Role")
st.pyplot(fig_line)

# -----------------------------
# Model pipeline
# -----------------------------
categorical_features = ["Education", "Role", "City", "CompanySize"]
numeric_features = ["Experience"]

def build_pipeline():
    cat = Pipeline(steps=[("ohe", OneHotEncoder(handle_unknown="ignore"))])
    num = Pipeline(steps=[("scaler", StandardScaler())])
    preprocessor = ColumnTransformer([
        ("num", num, numeric_features),
        ("cat", cat, categorical_features),
    ])
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

# -----------------------------
# Training / Loading
# -----------------------------
model = None

if load_button:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        st.sidebar.success("Model loaded successfully.")
    else:
        st.sidebar.error("No model found at ./salary_model.joblib")

if train_button:
    X = df[numeric_features + categorical_features]
    y = df["Salary"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    st.success("✅ Training completed!")
    st.metric("Mean Absolute Error", f"{mae:.2f}")
    st.metric("Mean Squared Error", f"{mse:.2f}")
    st.metric("R² Score", f"{r2:.2f}")

    joblib.dump(pipe, MODEL_PATH)
    st.sidebar.success(f"Model saved to {MODEL_PATH}")
    model = pipe

if save_button and model is not None:
    joblib.dump(model, MODEL_PATH)
    st.sidebar.success("Model saved successfully.")

# -----------------------------
# Whole dataset prediction visuals
# -----------------------------
preds_all = None
if model is not None:
    X_all = df[numeric_features + categorical_features]
    preds_all = model.predict(X_all)

# -----------------------------
# Prediction section
# -----------------------------
st.header("💰 Make a Prediction")

col1, col2, col3 = st.columns(3)
with col1:
    exp = st.number_input("Years of Experience", min_value=0.0, max_value=50.0, value=3.0, step=0.5)
    edu = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"])
    role = st.selectbox("Role", ["Data Analyst", "Data Scientist", "ML Engineer", "Software Engineer", "Product Manager"])
with col2:
    city = st.selectbox("City", ["Delhi", "Bengaluru", "Mumbai", "Pune", "Hyderabad", "Chennai"])
    company = st.selectbox("Company Size", ["Small", "Medium", "Large"])
    predict_btn = st.button("Predict Salary")

if predict_btn:
    if model is None:
        st.error("⚠ Train or load a model first!")
    else:
        input_df = pd.DataFrame([{
            "Experience": exp,
            "Education": edu,
            "Role": role,
            "City": city,
            "CompanySize": company,
        }])
        pred = model.predict(input_df)[0]
        st.success(f"💰 Estimated Salary: ₹ {pred:.2f} LPA")

# -----------------------------
# Predicted vs Actual (line + scatter)
# -----------------------------
st.markdown("---")
st.subheader("📊 Model Predictions on Whole Dataset")

if preds_all is not None:
    fig_a, ax_a = plt.subplots(figsize=(6, 4))
    ax_a.scatter(df["Salary"], preds_all, alpha=0.6)
    ax_a.plot([df["Salary"].min(), df["Salary"].max()], [df["Salary"].min(), df["Salary"].max()], "r--")
    ax_a.set_xlabel("Actual Salary")
    ax_a.set_ylabel("Predicted Salary")
    st.pyplot(fig_a)
else:
    st.info("Train or load a model to see predictions.")

# -----------------------------
# Salary distribution
# -----------------------------
if df is not None:
    st.subheader("Salary Distribution")
    fig_d, ax_d = plt.subplots(figsize=(8, 3))
    sns.histplot(df["Salary"], kde=True, bins=30, ax=ax_d)
    ax_d.set_xlabel("Salary (LPA)")
    st.pyplot(fig_d)

# -----------------------------
# Download section
# -----------------------------
st.markdown("---")
st.subheader("📥 Download sample dataset")
sample_df = generate_sample_data(n=300)
csv = sample_df.to_csv(index=False).encode("utf-8")
st.download_button("Download sample CSV", data=csv, file_name="salary_sample.csv", mime="text/csv")

st.caption("Built with ❤️ using Streamlit & Scikit-learn | © 2025 Salary Predictor App")
