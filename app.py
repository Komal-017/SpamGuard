
import matplotlib.pyplot as plt
import streamlit as st
import joblib
import re
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime


# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Spam Detection AI",
    page_icon="📩",
    layout="wide"
)


# -------------------------------
# Load Model
# -------------------------------

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# -------------------------------
# NLP Preprocessing
# -------------------------------

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess_text(text):

    text = text.lower()

    text = re.sub(
        "[^a-z]",
        " ",
        text
    )

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)
    
def generate_pdf(message, prediction, confidence):

    filename = "Spam_Detection_Report.pdf"


    doc = SimpleDocTemplate(
        filename
    )


    styles = getSampleStyleSheet()


    content = []


    title = Paragraph(
        "Spam Detection Report",
        styles["Title"]
    )


    content.append(title)

    content.append(
        Spacer(1,20)
    )


    details = f"""

    <b>Message:</b><br/>
    {message}
    <br/><br/>

    <b>Prediction:</b>
    {prediction}

    <br/><br/>

    <b>Confidence Score:</b>
    {confidence}

    <br/><br/>

    <b>Model:</b>
    Support Vector Machine

    <br/><br/>

    <b>Technique:</b>
    TF-IDF + NLP

    <br/><br/>

    <b>Date:</b>
    {datetime.now().strftime("%d-%m-%Y %H:%M")}

    """


    content.append(
        Paragraph(
            details,
            styles["BodyText"]
        )
    )


    doc.build(content)


    return filename


# -------------------------------
# Session History
# -------------------------------

if "history" not in st.session_state:
    st.session_state.history = []



# -------------------------------
# CSS Styling
# -------------------------------

st.markdown(
"""
<style>

.title{

font-size:45px;
font-weight:800;
text-align:center;

}

.subtitle{

text-align:center;
font-size:20px;
color:gray;

}


.result-card{

padding:25px;
border-radius:20px;
text-align:center;
font-size:30px;
font-weight:bold;

background:#262730;

}


</style>

""",
unsafe_allow_html=True
)



# -------------------------------
# Header
# -------------------------------

st.markdown(
"""
<h1 class="title">
📩 Spam Detection System
</h1>

<p class="subtitle">
NLP + Machine Learning Based SMS Classifier
</p>

""",
unsafe_allow_html=True
)



# -------------------------------
# Sidebar Dashboard
# -------------------------------

st.sidebar.title("📊 Dashboard")

st.sidebar.write(
"Total Predictions:",
len(st.session_state.history)
)


st.sidebar.info(
"""
Model:
Support Vector Machine

Technique:
TF-IDF + NLP
"""
)



# -------------------------------
# Input
# -------------------------------


message = st.text_area(
"✍️ Enter SMS Message",
height=150,
placeholder=
"Example: You won a free lottery prize..."
)



# -------------------------------
# Prediction
# -------------------------------


if st.button(
"🚀 Analyze Message",
use_container_width=True
):

    if message.strip()=="":

        st.warning(
            "Please enter a message"
        )


    else:

        cleaned_text = preprocess_text(message)


        vector = vectorizer.transform(
            [cleaned_text]
        )


        prediction = model.predict(
            vector
        )


        score = model.decision_function(
            vector
        )[0]


        confidence = abs(score)


        if prediction[0]==1:

            result="SPAM 🚨"


        else:

            result="HAM ✅"
            
        st.session_state.last_result = result
        st.session_state.last_message = message
        st.session_state.last_confidence = confidence     



        # Store History

        st.session_state.history.append(
            {
            "Message":message[:40],
            "Prediction":result,
            "Confidence":round(confidence,2)
            }
        )


        st.divider()


        # Result

        st.markdown(
        f"""
        <div class="result-card">

        {result}

        </div>
        """,
        unsafe_allow_html=True
        )


        col1,col2,col3 = st.columns(3)


        with col1:

            st.metric(
            "Characters",
            len(message)
            )


        with col2:

            st.metric(
            "Words",
            len(message.split())
            )


        with col3:

            st.metric(
            "Confidence",
            f"{confidence:.2f}"
            )



# -------------------------------
# History Section
# -------------------------------


if len(st.session_state.history)>0:


    st.divider()

    st.subheader(
        "📜 Prediction History"
    )


    history_df = pd.DataFrame(
        st.session_state.history
    )


    st.dataframe(
        history_df,
        use_container_width=True
    )



# -------------------------------
# Footer
# -------------------------------

st.divider()

st.caption(
"Built with Python | NLP | TF-IDF | Machine Learning | Streamlit"
)
# -------------------------------
# Analytics Dashboard
# -------------------------------

if len(st.session_state.history) > 0:

    st.divider()

    st.subheader(
        "📊 Spam Detection Analytics"
    )


    history_df = pd.DataFrame(
        st.session_state.history
    )


    # Count Prediction Types

    prediction_count = (
        history_df["Prediction"]
        .value_counts()
    )


    col1, col2 = st.columns(2)


    # Pie Chart

    with col1:

        st.write(
            "### Message Distribution"
        )

        fig1, ax1 = plt.subplots()

        ax1.pie(
            prediction_count.values,
            labels=prediction_count.index,
            autopct="%1.1f%%"
        )

        ax1.set_title(
            "Spam vs Ham Ratio"
        )

        st.pyplot(fig1)



    # Bar Chart

    with col2:

        st.write(
            "### Prediction Count"
        )


        fig2, ax2 = plt.subplots()


        ax2.bar(
            prediction_count.index,
            prediction_count.values
        )


        ax2.set_xlabel(
            "Category"
        )

        ax2.set_ylabel(
            "Count"
        )


        ax2.set_title(
            "Detection Statistics"
        )


        st.pyplot(fig2)


# -------------------------------
# PDF Report
# -------------------------------

if "last_result" in st.session_state:


    st.divider()

    st.subheader(
        "📄 Generate Report"
    )


    if st.button(
        "Create PDF Report"
    ):


        file = generate_pdf(
            st.session_state.last_message,
            st.session_state.last_result,
            round(
                st.session_state.last_confidence,
                2
            )
        )


        with open(file,"rb") as pdf:


            st.download_button(
                label="⬇️ Download Report",
                data=pdf,
                file_name=file,
                mime="application/pdf"
            )        
