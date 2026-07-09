import streamlit as st
import pandas as pd
import plotly.express as px

from src.predict import Predictor
from config.config import DATASET_PATH

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Teaching Assistance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Custom CSS
# --------------------------------------------------

st.markdown(
    """
<style>

.block-container{
    padding-top:1.5rem;
    padding-bottom:1rem;
}

.main-title{
    font-size:42px;
    font-weight:700;
    color:#2E86DE;
}

.sub-title{
    font-size:18px;
    color:#AAB7B8;
}

.metric-card{
    background:#111827;
    border-radius:12px;
    padding:18px;
    border:1px solid #2C3E50;
}

.prediction-card{
    background:#0E1117;
    padding:22px;
    border-radius:15px;
    border:2px solid #3498DB;
}

.footer{
    text-align:center;
    color:gray;
    padding:20px;
    font-size:14px;
}

</style>
""",
    unsafe_allow_html=True
)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

df = pd.read_csv(
    DATASET_PATH,
    header=None
)

df.columns = [
    "English Speaker",
    "Course Instructor",
    "Course",
    "Semester",
    "Class Size",
    "Class"
]

predictor = Predictor()

# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
<div class='main-title'>
🎓 Teaching Assistance Prediction System
</div>

<div class='sub-title'>
Professional Machine Learning Dashboard
</div>
""",
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# Top Metrics
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Dataset Size",
        len(df)
    )

with col2:

    st.metric(
        "Features",
        5
    )

with col3:

    st.metric(
        "Target Classes",
        df["Class"].nunique()
    )

with col4:

    st.metric(
        "Algorithms",
        5
    )

st.divider()

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("⚙️ Prediction Panel")

st.sidebar.markdown(
    """
Provide the course details below and
predict the Teaching Assistant evaluation.
"""
)

english_speaker = st.sidebar.selectbox(
    "English Speaker",
    sorted(df["English Speaker"].unique())
)

course_instructor = st.sidebar.selectbox(
    "Course Instructor",
    sorted(df["Course Instructor"].unique())
)

course = st.sidebar.selectbox(
    "Course",
    sorted(df["Course"].unique())
)

semester = st.sidebar.selectbox(
    "Semester",
    sorted(df["Semester"].unique())
)

class_size = st.sidebar.slider(
    "Class Size",
    min_value=int(df["Class Size"].min()),
    max_value=int(df["Class Size"].max()),
    value=int(df["Class Size"].median())
)

predict_btn = st.sidebar.button(
    "🚀 Predict",
    use_container_width=True
)

# --------------------------------------------------
# Prediction Section
# --------------------------------------------------

st.subheader("🤖 Teaching Assistant Prediction")

prediction_placeholder = st.empty()

if predict_btn:

    prediction = predictor.predict(
        english_speaker,
        course_instructor,
        course,
        semester,
        class_size
    )

    prediction_map = {
        1: "Low",
        2: "Medium",
        3: "High"
    }

    result = prediction_map.get(
        prediction,
        str(prediction)
    )

    color = {
        "Low": "#e74c3c",
        "Medium": "#f39c12",
        "High": "#2ecc71"
    }

    prediction_placeholder.markdown(
        f"""
<div class="prediction-card">

<h2 style="text-align:center;color:white;">
Prediction Result
</h2>

<h1 style="
text-align:center;
color:{color[result]};
font-size:55px;
">

{result}

</h1>

</div>
""",
        unsafe_allow_html=True
    )

else:

    prediction_placeholder.info(
        "👈 Fill the details from the sidebar and click **Predict**."
    )

st.divider()

# --------------------------------------------------
# Dashboard Analytics
# --------------------------------------------------

st.subheader("📊 Dataset Analytics")

tab1, tab2, tab3 = st.tabs(
    [
        "📈 Overview",
        "📊 Visualizations",
        "🗂 Dataset"
    ]
)

# ==================================================
# OVERVIEW
# ==================================================

with tab1:

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Dataset Information")

        info_df = pd.DataFrame(
            {
                "Property": [
                    "Rows",
                    "Columns",
                    "Missing Values",
                    "Duplicate Rows"
                ],
                "Value": [
                    len(df),
                    len(df.columns),
                    int(df.isna().sum().sum()),
                    int(df.duplicated().sum())
                ]
            }
        )

        st.dataframe(
            info_df,
            use_container_width=True,
            hide_index=True
        )

    with col2:

        st.markdown("### Target Distribution")

        class_counts = (
            df["Class"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        class_counts.columns = [
            "Class",
            "Count"
        ]

        fig = px.pie(
            class_counts,
            values="Count",
            names="Class",
            hole=0.55,
            title="Teaching Assistant Classes"
        )

        fig.update_layout(
            height=420
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# ==================================================
# VISUALIZATIONS
# ==================================================

with tab2:

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Class Size Distribution")

        fig = px.histogram(
            df,
            x="Class Size",
            nbins=15,
            title="Distribution of Class Size"
        )

        fig.update_layout(
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.markdown("### Semester Distribution")

        semester_df = (
            df["Semester"]
            .value_counts()
            .reset_index()
        )

        semester_df.columns = [
            "Semester",
            "Count"
        ]

        fig = px.bar(
            semester_df,
            x="Semester",
            y="Count",
            title="Semester Frequency"
        )

        fig.update_layout(
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("### Instructor Distribution")

    instructor_df = (
        df["Course Instructor"]
        .value_counts()
        .head(15)
        .reset_index()
    )

    instructor_df.columns = [
        "Instructor",
        "Count"
    ]

    fig = px.bar(
        instructor_df,
        x="Instructor",
        y="Count",
        title="Top Course Instructors"
    )

    fig.update_layout(
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==================================================
# DATASET
# ==================================================

with tab3:

    st.markdown("### Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.download_button(
        label="⬇ Download Dataset",
        data=df.to_csv(index=False),
        file_name="Teaching_Assistance.csv",
        mime="text/csv"
    )

st.divider()

# --------------------------------------------------
# Model Information
# --------------------------------------------------

st.subheader("🧠 Machine Learning Model")

col1, col2 = st.columns([2, 1])

with col1:

    st.markdown(
        """
### Model Pipeline

The prediction system follows the pipeline below:

1. Load trained model (`model.pkl`)
2. Load preprocessing pipeline (`preprocessor.pkl`)
3. Transform user inputs
4. Generate prediction
5. Display Teaching Assistant evaluation

The application uses a trained machine learning classifier
selected automatically during the training phase based on
its predictive performance.
"""
    )

with col2:

    st.info(
        """
### Technology Stack

- Python
- Streamlit
- Scikit-learn
- Plotly
- Pandas
- Joblib
"""
    )

st.divider()

# --------------------------------------------------
# Dataset Summary
# --------------------------------------------------

st.subheader("📋 Dataset Summary")

summary = pd.DataFrame(
    {
        "Feature": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Unique Values": [df[col].nunique() for col in df.columns],
        "Missing Values": [df[col].isna().sum() for col in df.columns],
    }
)

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True
)

st.divider()

# --------------------------------------------------
# About Project
# --------------------------------------------------

st.subheader("📖 About")

st.markdown(
    """
This application predicts the evaluation class of a Teaching Assistant
using a trained Machine Learning model.

### Features

- Interactive Prediction
- Dataset Analytics
- Professional Dashboard
- Plotly Visualizations
- Production-ready ML Pipeline
- Model Serialization using Joblib
"""
)

st.divider()

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.markdown(
    """
<div class="footer">

Developed for Teaching Assistance Prediction</b>

<br><br>

Built using ❤️ with Streamlit, Plotly and Scikit-learn

</div>
""",
    unsafe_allow_html=True
)