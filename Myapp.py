import streamlit as st
import tempfile
import base64
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="📘 C++ Document Assistant",
    page_icon="📘",
    layout="wide"
)

# ---------------- BACKGROUND IMAGE ----------------
def add_bg():
    with open("messi.jpg", "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpeg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        h1, h2, h3, p, label {{
            color: white !important;
        }}

        .stTextInput input {{
            background-color: rgba(255,255,255,0.85);
            color: black;
            border-radius: 10px;
        }}

        .stFileUploader {{
            background-color: rgba(255,255,255,0.15);
            padding: 10px;
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg()

# ---------------- TITLE ----------------
st.title("⚽ MESSI THE GOAT ")
st.write("Upload a text file and ask questions about it.")

# ---------------- FILE UPLOADER ----------------
uploaded_file = st.file_uploader(
    "📂 Upload a .txt file",
    type=["txt"]
)

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    final_documents = splitter.split_documents(documents)

    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(final_documents, embedding)

    st.success("✅ Document processed successfully!")

    query = st.text_input("💬 Ask a question about the uploaded document")

    if query:
        docs = db.similarity_search(query, k=3)

        st.subheader("📄 Relevant Chunks")

        for i, doc in enumerate(docs, start=1):
            st.markdown(f"### Result {i}")
            st.write(doc.page_content)
            st.divider()