import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page Config ──
st.set_page_config(
    page_title="LoanSense — Credit Decision Engine",
    page_icon="🏦",
    layout="wide"
)

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

* { font-family: 'Poppins', sans-serif; }

.main { background: linear-gradient(135deg, #0a0f2e 0%, #1a237e 50%, #0d47a1 100%); }

.stApp { background: linear-gradient(135deg, #0a0f2e 0%, #1a237e 50%, #0d47a1 100%); }

.hero-title {
    font-size: 52px;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(90deg, #FFD700, #FFA500, #FFD700);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0px;
    padding-top: 20px;
}

.hero-subtitle {
    font-size: 16px;
    text-align: center;
    color: #90CAF9;
    margin-bottom: 30px;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.card {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 215, 0, 0.3);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
    backdrop-filter: blur(10px);
}

.section-title {
    font-size: 18px;
    font-weight: 600;
    color: #FFD700;
    margin-bottom: 16px;
    border-bottom: 1px solid rgba(255,215,0,0.3);
    padding-bottom: 8px;
}

.approved-box {
    background: linear-gradient(135deg, #1B5E20, #2E7D32);
    border: 2px solid #69F0AE;
    border-radius: 16px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

.rejected-box {
    background: linear-gradient(135deg, #B71C1C, #C62828);
    border: 2px solid #FF5252;
    border-radius: 16px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

.result-title {
    font-size: 36px;
    font-weight: 700;
    color: white;
    margin-bottom: 8px;
}

.result-subtitle {
    font-size: 16px;
    color: rgba(255,255,255,0.8);
}

.metric-card {
    background: rgba(255,215,0,0.1);
    border: 1px solid rgba(255,215,0,0.4);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #FFD700;
}

.metric-label {
    font-size: 12px;
    color: #90CAF9;
    text-transform: uppercase;
    letter-spacing: 1px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stNumberInput"] label {
    color: #E3F2FD !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}

.stButton button {
    background: linear-gradient(90deg, #FFD700, #FFA500) !important;
    color: #0a0f2e !important;
    font-weight: 700 !important;
    font-size: 18px !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 16px 32px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: all 0.3s !important;
}

.stButton button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(255,215,0,0.4) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Load & Train Model ──
@st.cache_resource
def train_model():
    df = pd.read_csv('train.csv')
    df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
    df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
    df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
    df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
    le = LabelEncoder()
    for col in ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']:
        df[col] = le.fit_transform(df[col])
    X = df.drop(columns=['Loan_ID', 'Loan_Status'])
    y = df['Loan_Status']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model, scaler, df

model, scaler, df = train_model()

# ── Hero Header ──
st.markdown('<div class="hero-title">🏦 LoanSense</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">AI Powered Credit Decision Engine</div>', unsafe_allow_html=True)

st.markdown("---")

# ── Metrics Row ──
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('''<div class="metric-card">
        <div class="metric-value">614</div>
        <div class="metric-label">Training Records</div>
    </div>''', unsafe_allow_html=True)
with col2:
    st.markdown('''<div class="metric-card">
        <div class="metric-value">79%</div>
        <div class="metric-label">Model Accuracy</div>
    </div>''', unsafe_allow_html=True)
with col3:
    st.markdown('''<div class="metric-card">
        <div class="metric-value">11</div>
        <div class="metric-label">Features Analyzed</div>
    </div>''', unsafe_allow_html=True)
with col4:
    st.markdown('''<div class="metric-card">
        <div class="metric-value">LR</div>
        <div class="metric-label">Logistic Regression</div>
    </div>''', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main Layout ──
left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👤 Personal Information</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    with c2:
        married = st.selectbox("Married", ["Yes", "No"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    st.markdown('<div class="section-title">💰 Financial Information</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        applicant_income = st.number_input("Applicant Income (₹)", min_value=0, max_value=100000, value=5000, step=500)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, max_value=700, value=150, step=10)
    with c4:
        coapplicant_income = st.number_input("Coapplicant Income (₹)", min_value=0, max_value=50000, value=2000, step=500)
        loan_term = st.selectbox("Loan Term (months)", [360, 180, 480, 300, 84, 60])

    credit_history = st.selectbox("Credit History", ["Good (1.0)", "Bad (0.0)"])
    st.markdown('</div>', unsafe_allow_html=True)

    predict_btn = st.button("🔍 Analyze & Predict Loan Eligibility")

with right_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title"> Dataset Insights</div>', unsafe_allow_html=True)

    df_viz = pd.read_csv('train.csv')

    fig, axes = plt.subplots(2, 1, figsize=(5, 6))
    fig.patch.set_facecolor('#0a0f2e')

    axes[0].set_facecolor('#0d1b4b')
    df_viz['Loan_Status'].value_counts().plot(
        kind='bar', ax=axes[0],
        color=['#FFD700', '#1565C0'],
        edgecolor='none'
    )
    axes[0].set_title('Loan Approval Distribution', color='#FFD700', fontsize=11, pad=10)
    axes[0].tick_params(colors='white', rotation=0)
    axes[0].set_xlabel('')
    axes[0].spines['bottom'].set_color('#333')
    axes[0].spines['left'].set_color('#333')
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    axes[1].set_facecolor('#0d1b4b')
    credit_counts = df_viz.groupby(['Credit_History', 'Loan_Status']).size().unstack()
    credit_counts.plot(
        kind='bar', ax=axes[1],
        color=['#FF5252', '#69F0AE'],
        edgecolor='none'
    )
    axes[1].set_title('Credit History vs Approval', color='#FFD700', fontsize=11, pad=10)
    axes[1].tick_params(colors='white', rotation=0)
    axes[1].set_xlabel('')
    axes[1].legend(['Rejected', 'Approved'], facecolor='#0d1b4b', labelcolor='white', fontsize=8)
    axes[1].spines['bottom'].set_color('#333')
    axes[1].spines['left'].set_color('#333')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    plt.tight_layout()
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Prediction Result ──
if predict_btn:
    gender_enc = 1 if gender == "Male" else 0
    married_enc = 1 if married == "Yes" else 0
    dep_map = {"0": 0, "1": 1, "2": 2, "3+": 3}
    dep_enc = dep_map[dependents]
    edu_enc = 0 if education == "Graduate" else 1
    se_enc = 1 if self_employed == "Yes" else 0
    prop_map = {"Rural": 0, "Semiurban": 1, "Urban": 2}
    prop_enc = prop_map[property_area]
    credit_enc = 1.0 if credit_history == "Good (1.0)" else 0.0

    input_data = pd.DataFrame([[gender_enc, married_enc, dep_enc, edu_enc, se_enc,
                                 applicant_income, coapplicant_income, loan_amount,
                                 loan_term, credit_enc, prop_enc]],
                               columns=['Gender', 'Married', 'Dependents', 'Education',
                                        'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome',
                                        'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
                                        'Property_Area'])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0]

    st.markdown("<br>", unsafe_allow_html=True)

    if prediction[0] == 1:
        st.markdown(f'''
        <div class="approved-box">
            <div class="result-title">✅ LOAN APPROVED!</div>
            <div class="result-subtitle">This applicant is eligible for the loan</div>
            <br>
            <div style="color:#69F0AE; font-size:22px; font-weight:700;">
                Confidence: {probability[1]*100:.1f}%
            </div>
        </div>''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="rejected-box">
            <div class="result-title">❌ LOAN REJECTED!</div>
            <div class="result-subtitle">This applicant does not meet the criteria</div>
            <br>
            <div style="color:#FF5252; font-size:22px; font-weight:700;">
                Risk Score: {probability[0]*100:.1f}%
            </div>
        </div>''', unsafe_allow_html=True)