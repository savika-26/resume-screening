import streamlit as st
import pandas as pd
import os
import pdfplumber
from sentence_transformers import SentenceTransformer, util
import nltk
from nltk.corpus import stopwords
import string
import re

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI Resume Screening ATS", layout="wide")

st.title("📄 AI Resume Screening System (ATS)")
st.caption("Simple Resume Matching (No Email)")

os.makedirs("resumes", exist_ok=True)
DATA_FILE = "data.csv"

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ---------------- NLP ----------------
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [w for w in words if w not in string.punctuation]
    return " ".join(words)

# ---------------- PDF ----------------
def extract_text(file_path):
    text = ""
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except:
        pass
    return text

# ---------------- SCORE ----------------
def calculate_score(resume_text, jd_embedding):
    resume_emb = model.encode(resume_text, convert_to_tensor=True)
    return util.cos_sim(resume_emb, jd_embedding).item()

# ---------------- SAVE ----------------
def save_data(row):
    df = pd.DataFrame([row])
    if not os.path.exists(DATA_FILE):
        df.to_csv(DATA_FILE, index=False)
    else:
        df.to_csv(DATA_FILE, mode='a', header=False, index=False)

# ---------------- VALIDATION ----------------
def is_valid_phone(phone):
    return phone.isdigit() and len(phone) == 10

def is_valid_email(email):
    return re.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', email)

# ---------------- SESSION ----------------
if "role" not in st.session_state:
    st.session_state.role = None

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔐 Login")

if st.session_state.role:
    st.sidebar.success(f"Logged in as {st.session_state.role}")

    if st.sidebar.button("Logout"):
        st.session_state.role = None
        st.rerun()

else:
    role = st.sidebar.selectbox("Login as", ["Candidate", "HR"])
    password = st.sidebar.text_input("Password", type="password")

    if st.sidebar.button("Login"):
        if role == "HR" and password == "admin123":
            st.session_state.role = "HR"
            st.rerun()
        elif role == "Candidate":
            st.session_state.role = "Candidate"
            st.rerun()
        else:
            st.error("Invalid Credentials")

# ---------------- CANDIDATE ----------------
if st.session_state.role == "Candidate":

    st.subheader("👤 Candidate Form")

    name = st.text_input("Name")
    email = st.text_input("Email")
    phone = st.text_input("Phone (10 digits)")
    resumes = st.file_uploader("Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

    if st.button("Submit"):

        if not name or not email or not phone or not resumes:
            st.warning("Please fill all fields")

        elif not is_valid_email(email):
            st.error("❌ Invalid email format")

        elif not is_valid_phone(phone):
            st.error("❌ Phone must be 10 digits")

        else:
            if os.path.exists(DATA_FILE):
                df = pd.read_csv(DATA_FILE)
                if email in df["Email"].values:
                    st.error("⚠️ You already applied")
                    st.stop()

            for resume in resumes:
                file_path = f"resumes/{name}_{resume.name}"

                with open(file_path, "wb") as f:
                    f.write(resume.getbuffer())

                save_data({
                    "Name": name.strip(),
                    "Email": email.strip(),
                    "Phone": phone.strip(),
                    "Resume": os.path.basename(file_path)
                })

            st.success(f"✅ {len(resumes)} resumes uploaded")

# ---------------- HR ----------------
elif st.session_state.role == "HR":

    st.subheader("👨‍💼 HR Dashboard")

    jd = st.text_area("Enter Job Description")

    threshold = 0.5  # ✅ Fixed

    if st.button("Run Screening"):

        if not jd.strip():
            st.warning("Enter Job Description")

        elif not os.path.exists(DATA_FILE):
            st.warning("No candidates found")

        else:
            df = pd.read_csv(DATA_FILE)

            # 🔥 REMOVE EmailSent permanently
            if "EmailSent" in df.columns:
                df = df.drop(columns=["EmailSent"])
                df.to_csv(DATA_FILE, index=False)

            jd_embedding = model.encode(preprocess(jd), convert_to_tensor=True)

            scores = []

            for i in range(len(df)):
                file_path = f"resumes/{df['Resume'][i]}"

                if not os.path.exists(file_path):
                    scores.append(0)
                    continue

                text = preprocess(extract_text(file_path))
                score = calculate_score(text, jd_embedding) if text else 0
                scores.append(score)

            df["Score"] = scores
            df["Score %"] = (df["Score"] * 100).round(2)

            df = df.sort_values(by="Score", ascending=False).reset_index(drop=True)
            df["Rank"] = df.index + 1

            df["Status"] = df["Score"].apply(
                lambda x: "✅ Selected" if x >= threshold else "❌ Rejected"
            )

            st.success("Analysis Complete")

            # All candidates
            st.subheader("📊 All Candidates")
            st.dataframe(df)

            # Selected / Rejected
            selected = df[df["Status"] == "✅ Selected"]
            rejected = df[df["Status"] == "❌ Rejected"]

            st.subheader("🏆 Selected Candidates")
            st.dataframe(selected if len(selected) > 0 else df.head(0))

            st.subheader("❌ Rejected Candidates")
            st.dataframe(rejected if len(rejected) > 0 else df.head(0))

            # Download resumes
            st.subheader("📂 Selected Resumes")

            if len(selected) == 0:
                st.warning("No selected candidates")
            else:
                for i in range(len(selected)):
                    name = selected.iloc[i]["Name"]
                    file_path = f"resumes/{selected.iloc[i]['Resume']}"

                    with st.expander(f"👤 {name}"):
                        with open(file_path, "rb") as f:
                            st.download_button(
                                "⬇ Download Resume",
                                f,
                                file_name=selected.iloc[i]["Resume"]
                            )

# ---------------- DEFAULT ----------------
else:
    st.title("🔐 Please Login from Sidebar")