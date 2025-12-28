import os
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader

import google.generativeai as genai

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# ===================== PAGE CONFIG (MUST BE FIRST) =====================
st.set_page_config(
    page_title="Conversational AI Chatbot",
    layout="wide"
)

# ===================== LOAD ENV & GEMINI =====================
load_dotenv()
genai.configure(api_key=os.getenv("google_api_key"))


# ===================== BACKGROUND FUNCTION =====================
def set_background_picture(url):
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background: url("{url}");
            background-size: cover;
        }}
        [data-testid="stSidebar"] {{
            background: url("{url}");
            background-size: cover;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


# ===================== PDF TEXT EXTRACTION =====================
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text


# ===================== TEXT CHUNKING =====================
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)


# ===================== VECTOR STORE =====================
def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )
    vector_store = FAISS.from_texts(
        texts=text_chunks,
        embedding=embeddings
    )
    vector_store.save_local("faiss_index")


# ===================== QUESTION ANSWERING =====================
def answer_question(question):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )

    db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = db.similarity_search(question)

    model = genai.GenerativeModel("gemini-pro")
    response = model.generate_content(
        f"""
        Answer the question using ONLY the below context.

        Context:
        {docs}

        Question:
        {question}
        """
    )

    st.subheader("Answer")
    st.write(response.text)


# ===================== UI =====================
set_background_picture("https://i.imgur.com/EN8aa2k.jpg")

st.title("Conversational AI Chatbot 🤖")
st.write("Upload PDFs and ask questions")

pdf_docs = st.file_uploader(
    "Upload your PDF files",
    accept_multiple_files=True,
    type=["pdf"]
)

# ===================== PROCESS PDF =====================
if pdf_docs:
    with st.spinner("Processing PDF..."):
        raw_text = get_pdf_text(pdf_docs)
        text_chunks = get_text_chunks(raw_text)
        get_vector_store(text_chunks)
    st.success("PDF processed successfully")

# ===================== QUESTION INPUT =====================
user_question = st.text_input("Ask a question from the PDF")

if user_question:
    answer_question(user_question)
