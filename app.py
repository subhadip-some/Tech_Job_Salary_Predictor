import streamlit as st
import pandas as pd
import joblib

# CONFIG
st.set_page_config(page_title="Tech Salary Dashboard", layout="wide")

model = joblib.load("Tech_Salary_Model.pkl")
feature_cols = joblib.load("feature_columns.pkl")

st.title("💼 Tech Salary Prediction Dashboard")
st.write("Predict salary and explore insights visually")

# SIDEBAR INPUT
st.sidebar.header("Job Details Input")

Job_Title = st.sidebar.text_input("Job Title")
Company = st.sidebar.text_input("Company")
Company_Type = st.sidebar.selectbox("Company Type", ["Startup", "MNC", "Mid-size", "Government"])
Industry = st.sidebar.text_input("Industry")
City = st.sidebar.text_input("City")

Location_Tier = st.sidebar.selectbox("Location Tier", [1, 2, 3])
Experience_Level = st.sidebar.selectbox("Experience Level", ["Fresher", "Junior", "Mid", "Senior"])
Job_Type = st.sidebar.selectbox("Job Type", ["Full-time", "Part-time", "Internship", "Contract"])
Work_Mode = st.sidebar.selectbox("Work Mode", ["On-site", "Remote", "Hybrid"])

Skills_Required = st.sidebar.text_area("Skills")
Education_Required = st.sidebar.selectbox(
    "Education",
    ["High School", "Diploma", "Bachelor's", "Master's", "PhD"]
)

Openings = st.sidebar.number_input("Openings", 1, 100)
Applicants = st.sidebar.number_input("Applicants", 0, 10000)
Company_Rating = st.sidebar.slider("Company Rating", 0.0, 5.0, 3.5)

# PREDICTION BUTTON
if st.sidebar.button("Predict Salary"):

    # --------------------------
    # CREATE INPUT DF
    # --------------------------
    input_df = pd.DataFrame([{
        "Job_Title": Job_Title,
        "Company": Company,
        "Company_Type": Company_Type,
        "Industry": Industry,
        "City": City,
        "Location_Tier": Location_Tier,
        "Experience_Level": Experience_Level,
        "Job_Type": Job_Type,
        "Work_Mode": Work_Mode,
        "Skills_Required": Skills_Required,
        "Education_Required": Education_Required,
        "Openings": Openings,
        "Applicants": Applicants,
        "Company_Rating": Company_Rating
    }])

    # --------------------------
    # FIX 1: ALIGN COLUMNS
    # --------------------------
    input_df = input_df.reindex(columns=feature_cols)

    # --------------------------
    # FIX 2: CLEAN DATA SAFELY
    # --------------------------
    input_df = input_df.fillna("Unknown")
    input_df = input_df.replace("", "Unknown")

    for col in input_df.columns:
        input_df[col] = input_df[col].astype(str)

    # --------------------------
    # PREDICTION
    # --------------------------
    prediction = model.predict(input_df)[0]

    # --------------------------
    # METRICS
    # --------------------------
    col1, col2, col3 = st.columns(3)

    col1.metric("💰 Predicted Salary (LPA)", f"{prediction:.2f}")
    col2.metric("📍 Location Tier", Location_Tier)
    col3.metric("⭐ Company Rating", Company_Rating)

    st.success("Prediction completed successfully!")

    # --------------------------
    # CHART
    # --------------------------
    st.subheader("Salary Interpretation")

    chart_data = pd.DataFrame({
        "Category": ["Entry Level", "Your Prediction", "Senior Range"],
        "Salary_LPA": [3, prediction, 25]
    })

    st.bar_chart(chart_data.set_index("Category"))

    # --------------------------
    # INSIGHT
    # --------------------------
    st.subheader("Insight")

    if prediction < 5:
        st.info("This is entry-level salary range.")
    elif prediction < 15:
        st.info("This is mid-level tech salary range.")
    else:
        st.info("This is senior/high-paying role range.")