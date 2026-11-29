import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import io
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    Image
)


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Heart Disease Risk Profiler",
    page_icon="logo.png",
    layout="wide"
)


# --------------------------------------------------
# 2. CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background and text */
.stApp {
    background-color: #0B0F14;
    color: #E8EEF5;
}

/* Main headings */
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #F4F7FB;
}

/* Supporting text */
.subtitle {
    color: #A8B5C4;
    font-size: 16px;
}

.section-title {
    color: #F4F7FB;
    font-size: 24px;
    font-weight: bold;
}

/* Default text and headings */
.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp li {
    color: #E8EEF5;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #171E27;
    color: #F4F7FB;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #293746;
}

div[data-testid="stMetricLabel"] {
    color: #B7C4D1;
}

div[data-testid="stMetricValue"] {
    color: #35D0C5;
}

/* Buttons */
div.stButton > button {
    background-color: #00A99D;
    color: #FFFFFF;
    border: 1px solid #00A99D;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #007F78;
    color: #FFFFFF;
    border-color: #007F78;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111820;
}

section[data-testid="stSidebar"] * {
    color: #E8EEF5;
}

/* Input fields and dropdowns */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #171E27;
    color: #F4F7FB;
    border-color: #3A4A5A;
}

div[data-baseweb="select"] > div {
    background-color: #171E27;
    color: #F4F7FB;
    border-color: #3A4A5A;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background-color: #171E27;
    color: #F4F7FB;
}

/* Radio buttons and checkboxes */
.stRadio label,
.stCheckbox label {
    color: #E8EEF5;
}

/* Expanders and data containers */
div[data-testid="stExpander"] {
    background-color: #171E27;
    border: 1px solid #293746;
    border-radius: 10px;
}

div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
    border: 1px solid #293746;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #293746;
}

/* Links */
.stApp a {
    color: #35D0C5;
}
/* Alerts */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div {
    background: #1B2936 !important;
    border: 1px solid #35D0C5 !important;
    border-radius: 10px !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] div,
div[data-testid="stAlert"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD TRAINED MODELS AND DATASET
# --------------------------------------------------

@st.cache_resource
def load_models():

    nb_model = joblib.load(
        BASE_DIR / "gaussian_naive_bayes_model.pkl"
    )

    lr_model = joblib.load(
        BASE_DIR / "logistic_regression_model.pkl"
    )

    scaler = joblib.load(
        BASE_DIR / "standard_scaler.pkl"
    )

    return nb_model, lr_model, scaler


@st.cache_data
def load_dataset():

    return pd.read_csv(
        BASE_DIR / "cleaned_heart_disease.csv"
    )


try:
    nb_model, lr_model, scaler = load_models()
    df = load_dataset()

except Exception as e:

    st.error(f"Unable to load project files: {e}")

    st.info(
        "Check that all three model files and "
        "cleaned_heart_disease.csv are in the same folder as app.py."
    )

    st.stop()


# --------------------------------------------------
# 3A. PDF REPORT GENERATOR
# --------------------------------------------------

def create_patient_pdf(
    summary,
    model_name,
    prediction,
    probability,
    risk_factors,
    suggestions
):
    """Create a downloadable PDF containing the latest prediction report."""

    pdf_buffer = io.BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=19,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#123B4A"),
        spaceAfter=8
    )

    section_style = ParagraphStyle(
        "ReportSection",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#087F78"),
        spaceBefore=12,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13,
        spaceAfter=4
    )

    story = []

    # --------------------------------------------------
    # ADD PROJECT LOGO TO PDF
    # --------------------------------------------------

    logo_path = BASE_DIR / "logo.png"

    if logo_path.exists():

        logo = Image(
            str(logo_path),
            width=30 * mm,
            height=30 * mm,
            kind="proportional"
        )

        logo.hAlign = "CENTER"

        story.append(logo)
        story.append(Spacer(1, 4 * mm))

    # --------------------------------------------------
    # PDF TITLE
    # --------------------------------------------------

    story.append(
        Paragraph(
            "Heart Disease Risk Profiler",
            title_style
        )
    )

    story.append(Paragraph(
        "Patient Prediction Report and Clinical Data Summary",
        ParagraphStyle(
            "Subtitle",
            parent=body_style,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#52616B")
        )
    ))

    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph(
        f"Report generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        body_style
    ))

    story.append(HRFlowable(
        width="100%",
        thickness=0.8,
        color=colors.HexColor("#B7C9CE"),
        spaceBefore=4,
        spaceAfter=8
    ))

    story.append(
        Paragraph("1. Prediction Result", section_style)
    )

    prediction_text = (
        "Positive heart disease class"
        if int(prediction) == 1
        else "Negative heart disease class"
    )

    result_data = [
        ["Selected model", str(model_name)],
        ["Predicted class", prediction_text],
        [
            "Model-estimated positive-class probability",
            f"{probability:.2f}%"
        ]
    ]

    result_table = Table(
        result_data,
        colWidths=[75 * mm, 95 * mm]
    )

    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8F3F2")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#17252A")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C7D5D8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))

    story.append(result_table)

    # --------------------------------------------------
    # PATIENT CLINICAL DATA
    # --------------------------------------------------

    story.append(
        Paragraph("2. Patient Clinical Data", section_style)
    )

    patient_rows = [
        ["Clinical Attribute", "Entered Value"]
    ]

    for _, row in summary.iterrows():

        patient_rows.append([
            str(row["Clinical Attribute"]),
            str(row["Entered Value"])
        ])

    patient_table = Table(
        patient_rows,
        colWidths=[85 * mm, 85 * mm],
        repeatRows=1
    )

    patient_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087F78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C7D5D8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            colors.HexColor("#F2F6F7")
        ]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
    ]))

    story.append(patient_table)

    # --------------------------------------------------
    # CLINICAL RISK FACTOR OBSERVATIONS
    # --------------------------------------------------

    story.append(
        Paragraph("3. Clinical Risk Factor Observations", section_style)
    )

    if risk_factors:

        for index, (factor, explanation, suggestion) in enumerate(
            risk_factors, 1
        ):

            story.append(
                Paragraph(f"<b>{index}. {factor}</b>", body_style)
            )

            story.append(
                Paragraph(
                    f"Why it matters: {explanation}",
                    body_style
                )
            )

            story.append(
                Paragraph(
                    f"Suggested action: {suggestion}",
                    body_style
                )
            )

            story.append(Spacer(1, 2 * mm))

    else:

        story.append(Paragraph(
            "No predefined warning thresholds were triggered by the entered values. "
            "This does not rule out heart disease.",
            body_style
        ))

    # --------------------------------------------------
    # GENERAL RISK MANAGEMENT SUGGESTIONS
    # --------------------------------------------------

    story.append(
        Paragraph("4. General Risk Management Suggestions", section_style)
    )

    for item in suggestions:

        story.append(
            Paragraph(f"&bull; {item}", body_style)
        )

    story.append(Spacer(1, 5 * mm))

    story.append(HRFlowable(
        width="100%",
        thickness=0.6,
        color=colors.HexColor("#B7C9CE"),
        spaceBefore=4,
        spaceAfter=6
    ))

    story.append(Paragraph(
        "<b>Important medical disclaimer:</b> This report contains an academic "
        "machine-learning estimate based on the selected model and dataset. "
        "The probability is not a clinically validated individual risk score "
        "and this result is not a medical diagnosis. A low estimate does not "
        "rule out heart disease, and a high estimate does not confirm it. "
        "Consult a qualified healthcare professional for medical assessment.",
        body_style
    ))

    document.build(story)

    pdf_buffer.seek(0)

    return pdf_buffer.getvalue()


# --------------------------------------------------
# 4. FEATURE CONFIGURATION
# --------------------------------------------------

FEATURES = [
    "Age",
    "Sex",
    "Chest_Pain_Type",
    "Resting_Blood_Pressure",
    "Serum_Cholesterol",
    "Fasting_Blood_Sugar",
    "Resting_ECG_Results",
    "Maximum_Heart_Rate",
    "Exercise_Induced_Angina",
    "ST_Depression",
    "ST_Slope",
    "Number_of_Major_Vessels",
    "Thalassemia"
]

SCALED_FEATURES = [
    "Age",
    "Resting_Blood_Pressure",
    "Serum_Cholesterol",
    "Maximum_Heart_Rate",
    "ST_Depression"
]


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    logo_path = BASE_DIR / "logo.png"

    if logo_path.exists():

        st.image(
            str(logo_path),
            width=120
        )

    st.title("HeartCare AI")

    st.caption(
        "Heart Disease Risk Profiler "
        "& Clinical Explorer"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Heart Disease Risk Prediction",
            "Clinical Data Explorer",
            "About Project"
        ]
    )

    st.divider()

    st.caption("Machine Learning Based Clinical Analysis")


# --------------------------------------------------
# 6. HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        '<p class="main-title">Heart Disease Risk Profiler</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">An intelligent clinical data '
        'analysis and heart disease risk prediction platform.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Welcome to HeartCare AI")

    st.write("""
    This application uses machine learning to analyze
    clinical attributes and estimate the likelihood of
    heart disease.

    Two machine learning algorithms are used:

    - Gaussian Naive Bayes
    - Logistic Regression

    The application also provides clinical data exploration,
    risk-factor analysis and suggestions for managing
    modifiable risk factors.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Dataset Records",
            len(df)
        )

    with col2:

        st.metric(
            "ML Models",
            "2"
        )

    with col3:

        st.metric(
            "Clinical Features",
            "13"
        )

    st.divider()

    st.subheader("Main Features")

    c1, c2 = st.columns(2)

    with c1:

        st.info("""
        **Heart Disease Risk Prediction**

        Enter clinical information and obtain a
        machine learning prediction with a probability score.
        """)

    with c2:

        st.info("""
        **Clinical Data Explorer**

        Explore clinical attributes, distributions,
        statistical summaries and disease patterns.
        """)


# --------------------------------------------------
# 7. HEART DISEASE RISK PREDICTION
# --------------------------------------------------

elif page == "Heart Disease Risk Prediction":

    st.markdown(
        '<p class="main-title">Heart Disease Risk Prediction</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the patient's clinical information below."
    )

    st.divider()

    # Patient information

    st.subheader("1. Patient Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=45
        )

    with col2:

        sex = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

    with col3:

        cp = st.selectbox(
            "Chest Pain Type",
            [
                "Typical Angina",
                "Atypical Angina",
                "Non-Anginal Pain",
                "Asymptomatic"
            ]
        )

    st.divider()

    # Clinical measurements

    st.subheader("2. Clinical Measurements")

    col1, col2, col3 = st.columns(3)

    with col1:

        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=50,
            max_value=250,
            value=120
        )

    with col2:

        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=50,
            max_value=700,
            value=200
        )

    with col3:

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            ["No", "Yes"]
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        restecg = st.selectbox(
            "Resting ECG Results",
            [
                "Normal",
                "ST-T Wave Abnormality",
                "Left Ventricular Hypertrophy"
            ]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=50,
            max_value=250,
            value=150
        )

    with col3:

        exang = st.selectbox(
            "Exercise Induced Angina",
            ["No", "Yes"]
        )

    st.divider()

    # Additional clinical attributes

    st.subheader("3. Additional Clinical Attributes")

    col1, col2, col3 = st.columns(3)

    with col1:

        oldpeak = st.number_input(
            "ST Depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

    with col2:

        slope = st.selectbox(
            "ST Slope",
            [
                "Upsloping",
                "Flat",
                "Downsloping"
            ]
        )

    with col3:

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

    thal = st.selectbox(
        "Thalassemia",
        [
            "Normal",
            "Fixed Defect",
            "Reversible Defect"
        ]
    )

    st.divider()

    # Model selection

    st.subheader("4. Select Prediction Model")

    model_choice = st.radio(
        "Choose Machine Learning Algorithm",
        [
            "Gaussian Naive Bayes",
            "Logistic Regression"
        ],
        horizontal=True
    )

    st.divider()

    # --------------------------------------------------
    # 8. ENCODING AND PREDICTION
    # --------------------------------------------------

    if st.button("Analyze Heart Disease Risk"):

        cp_mapping = {
            "Typical Angina": 1,
            "Atypical Angina": 2,
            "Non-Anginal Pain": 3,
            "Asymptomatic": 4
        }

        restecg_mapping = {
            "Normal": 0,
            "ST-T Wave Abnormality": 1,
            "Left Ventricular Hypertrophy": 2
        }

        slope_mapping = {
            "Upsloping": 1,
            "Flat": 2,
            "Downsloping": 3
        }

        thal_mapping = {
            "Normal": 3,
            "Fixed Defect": 6,
            "Reversible Defect": 7
        }

        input_data = pd.DataFrame([{
            "Age": age,
            "Sex": 1 if sex == "Male" else 0,
            "Chest_Pain_Type": cp_mapping[cp],
            "Resting_Blood_Pressure": trestbps,
            "Serum_Cholesterol": chol,
            "Fasting_Blood_Sugar": 1 if fbs == "Yes" else 0,
            "Resting_ECG_Results": restecg_mapping[restecg],
            "Maximum_Heart_Rate": thalach,
            "Exercise_Induced_Angina": 1 if exang == "Yes" else 0,
            "ST_Depression": oldpeak,
            "ST_Slope": slope_mapping[slope],
            "Number_of_Major_Vessels": ca,
            "Thalassemia": thal_mapping[thal]
        }])

        try:

            # Scale the same numerical features used during training

            scaled_values = scaler.transform(
                input_data[SCALED_FEATURES]
            )

            input_data[SCALED_FEATURES] = scaled_values

            # Select model

            if model_choice == "Gaussian Naive Bayes":

                model = nb_model

            else:

                model = lr_model

            # Prediction

            prediction = model.predict(
                input_data[FEATURES]
            )[0]

            probabilities = model.predict_proba(
                input_data[FEATURES]
            )[0]

            classes = list(model.classes_)

            positive_index = classes.index(1)

            risk_probability = probabilities[positive_index] * 100

            # --------------------------------------------------
            # 9. DISPLAY RESULTS
            # --------------------------------------------------

            st.divider()

            st.subheader("5. Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Estimated Heart Disease Probability",
                    f"{risk_probability:.2f}%"
                )

            with col2:

                st.metric(
                    "Selected Model",
                    model_choice
                )

            st.progress(
                float(risk_probability / 100)
            )

            if prediction == 1:

                st.error(
                    "The model predicts a positive heart disease result."
                )

            else:

                st.success(
                    "The model predicts a negative heart disease result."
                )

            st.warning(
                "This is a machine learning estimate based on the "
                "dataset. It is not a medical diagnosis or a "
                "clinically validated individual risk calculator. "
                "Consult a qualified healthcare professional."
            )

            # --------------------------------------------------
            # 10. RISK FACTOR ANALYSIS
            # --------------------------------------------------

            st.divider()

            st.subheader("6. Clinical Risk Factor Analysis")

            risk_factors = []

            # Blood pressure

            if trestbps >= 140:

                risk_factors.append((
                    "High resting blood pressure",
                    "Elevated blood pressure can increase cardiovascular risk.",
                    "Monitor blood pressure regularly and discuss "
                    "management with a healthcare professional."
                ))

            elif trestbps >= 130:

                risk_factors.append((
                    "Elevated resting blood pressure",
                    "Blood pressure is above the usual optimal range.",
                    "Maintain regular monitoring and discuss "
                    "appropriate lifestyle changes with a clinician."
                ))

            # Cholesterol

            if chol >= 240:

                risk_factors.append((
                    "High serum cholesterol",
                    "High cholesterol can contribute to plaque buildup "
                    "in arteries.",
                    "Discuss a lipid profile and appropriate dietary "
                    "and medical management with a clinician."
                ))

            elif chol >= 200:

                risk_factors.append((
                    "Borderline high cholesterol",
                    "Cholesterol is above the desirable level.",
                    "Discuss cholesterol management and dietary "
                    "improvements with a healthcare professional."
                ))

            # Fasting blood sugar

            if fbs == "Yes":

                risk_factors.append((
                    "Elevated fasting blood sugar indicator",
                    "The selected value indicates fasting blood sugar "
                    "above 120 mg/dl.",
                    "Discuss blood glucose testing and monitoring "
                    "with a healthcare professional."
                ))

            # Exercise induced angina

            if exang == "Yes":

                risk_factors.append((
                    "Exercise-induced angina",
                    "Chest discomfort during exercise requires "
                    "medical evaluation.",
                    "Seek medical assessment before changing "
                    "your exercise routine."
                ))

            # ST depression

            if oldpeak > 1:

                risk_factors.append((
                    "Elevated ST depression",
                    "The entered ST depression value may indicate "
                    "an ECG abnormality.",
                    "Discuss the ECG findings with a cardiologist."
                ))

            # Chest pain

            if cp == "Asymptomatic":

                risk_factors.append((
                    "Asymptomatic chest pain category",
                    "This category is a clinical model input, "
                    "not proof of an absence of symptoms.",
                    "Discuss the complete clinical picture "
                    "with a healthcare professional."
                ))

            # Maximum heart rate

            if thalach < 100:

                risk_factors.append((
                    "Low maximum heart rate value",
                    "The entered maximum heart rate is relatively low.",
                    "Discuss this measurement in the context of "
                    "age, medication and exercise testing."
                ))

            # --------------------------------------------------
            # 11. EXPLANATION OF RISK
            # --------------------------------------------------

            if risk_factors:

                st.markdown(
                    "### Factors requiring attention"
                )

                st.write(
                    "The following entered values may deserve "
                    "further clinical attention:"
                )

                for index, (factor, explanation, suggestion) in enumerate(
                    risk_factors, 1
                ):

                    with st.expander(
                        f"{index}. {factor}",
                        expanded=True
                    ):

                        st.write("**Why it matters:**")
                        st.write(explanation)

                        st.write("**Suggested action:**")
                        st.write(suggestion)

            else:

                st.success(
                    "No predefined warning thresholds were triggered "
                    "by the entered values. This does not rule out "
                    "heart disease."
                )

            # --------------------------------------------------
            # 12. RISK REDUCTION SUGGESTIONS
            # --------------------------------------------------

            st.divider()

            st.subheader("7. Risk Management Suggestions")

            st.write("""
            The following are general preventive measures.
            They are not a substitute for individual medical advice.
            """)

            suggestions = [
                "Maintain a balanced diet with vegetables, fruits, "
                "whole grains and appropriate healthy fats.",

                "Discuss cholesterol and blood pressure management "
                "with a healthcare professional.",

                "Avoid tobacco and smoking.",

                "Maintain regular physical activity when medically "
                "appropriate.",

                "Monitor blood glucose when advised.",

                "Maintain a healthy body weight.",

                "Follow prescribed medication and attend regular "
                "health checkups."
            ]

            for suggestion in suggestions:

                st.write("✓ " + suggestion)

            st.info(
                "Important: The application does not recalculate "
                "a future risk score based on these suggestions. "
                "Changes in risk require new clinical measurements "
                "and a new assessment."
            )

            # --------------------------------------------------
            # 13. PATIENT INPUT SUMMARY
            # --------------------------------------------------

            st.divider()

            st.subheader("8. Patient Clinical Data Summary")

            summary = pd.DataFrame({
                "Clinical Attribute": [
                    "Age",
                    "Gender",
                    "Chest Pain",
                    "Blood Pressure",
                    "Cholesterol",
                    "Fasting Blood Sugar",
                    "Resting ECG",
                    "Maximum Heart Rate",
                    "Exercise Angina",
                    "ST Depression",
                    "ST Slope",
                    "Major Vessels",
                    "Thalassemia"
                ],

                "Entered Value": [
                    age,
                    sex,
                    cp,
                    trestbps,
                    chol,
                    fbs,
                    restecg,
                    thalach,
                    exang,
                    oldpeak,
                    slope,
                    ca,
                    thal
                ]
            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # 14. DOWNLOAD PATIENT PREDICTION REPORT
            # --------------------------------------------------

            st.divider()

            st.subheader("9. Download Patient Prediction Report")

            st.write(
                "Download a PDF containing the selected model's result, "
                "patient clinical details, risk-factor observations "
                "and general suggestions."
            )

            pdf_report = create_patient_pdf(
                summary=summary,
                model_name=model_choice,
                prediction=prediction,
                probability=risk_probability,
                risk_factors=risk_factors,
                suggestions=suggestions
            )

            st.download_button(
                label="Download PDF Report",
                data=pdf_report,
                file_name="heart_disease_patient_prediction_report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

            st.info(
                "Check that the feature order and preprocessing "
                "match the original model training."
            )


# --------------------------------------------------
# 14. CLINICAL DATA EXPLORER
# --------------------------------------------------

elif page == "Clinical Data Explorer":

    st.markdown(
        '<p class="main-title">Clinical Data Explorer</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Explore the cleaned heart disease dataset "
        "through statistical summaries and visualizations."
    )

    st.divider()

    # Dataset overview

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Records",
            df.shape[0]
        )

    with col2:

        st.metric(
            "Total Attributes",
            df.shape[1]
        )

    with col3:

        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    st.divider()

    # Dataset preview

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.divider()

    # Statistical summary

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.divider()

    # Feature selection

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if numeric_columns:

        st.subheader("Feature Distribution")

        selected_feature = st.selectbox(
            "Select Clinical Feature",
            numeric_columns
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.hist(
            df[selected_feature].dropna(),
            bins=20,
            edgecolor="black"
        )

        ax.set_title(
            f"Distribution of {selected_feature}"
        )

        ax.set_xlabel(selected_feature)
        ax.set_ylabel("Frequency")

        st.pyplot(fig)

        plt.close(fig)

    st.divider()

    # Correlation analysis

    st.subheader("Feature Correlation")

    correlation = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 7))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=90
    )

    ax.set_yticklabels(
        correlation.columns
    )

    fig.colorbar(image)

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # Missing values

    st.subheader("Missing Value Analysis")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if len(missing) > 0:

        st.bar_chart(missing)

    else:

        st.success(
            "No missing values found in the cleaned dataset."
        )


# --------------------------------------------------
# 15. ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<p class="main-title">About the Project</p>',
        unsafe_allow_html=True
    )

    st.subheader(
        "Heart Disease Risk Profiler and Clinical Explorer"
    )

    st.write("""
    This project focuses on analyzing clinical heart disease
    attributes and predicting heart disease using machine
    learning algorithms.

    **Dataset:**

    UCI Heart Disease Dataset (Cleveland).

    **Machine Learning Algorithms:**

    1. Gaussian Naive Bayes
    2. Logistic Regression

    **Project Activities:**

    - Clinical data cleaning and preprocessing.
    - Feature significance analysis.
    - Model training and evaluation.
    - Heart disease prediction.
    - Risk-factor analysis.
    - Clinical data visualization.

    **Technology Stack:**

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Scikit-learn
    - Streamlit
    - Joblib
    """)

    st.divider()

    st.info(
        "This project is developed for academic and "
        "educational purposes. Predictions must not be "
        "used as a substitute for professional medical diagnosis."
    )


# --------------------------------------------------
# 16. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <center>
    <p style="color:gray;">
    Heart Disease Risk Profiler and Clinical Explorer
    <br>
    Machine Learning Based Academic Project
    </p>
    </center>
    """,
    unsafe_allow_html=True
)
