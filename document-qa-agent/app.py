import streamlit as st
import pandas as pd
import PyPDF2
import docx
import os
from io import StringIO
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Configure the web page
st.set_page_config(page_title="Document QA Agent", layout="wide")
st.title("📄 Simple Document QA Agent")

# Sidebar for Setup requirements
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown("This agent requires a Groq API key to process text and answer questions.")
    os.environ["GROQ_API_KEY"] = st.text_input("Enter Groq API Key", type="password")

if not os.environ["GROQ_API_KEY"]:
    st.info("Please enter your Groq API key in the sidebar to begin.")
    st.stop()

# Temporary memory to store the document context
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- STEP 1: Upload Document ---
st.markdown("### 1. Upload a File")
uploaded_file = st.file_uploader("Upload PDF, CSV, TXT, or DOCX", type=["pdf", "docx", "csv", "txt"])

# --- STEP 2: Document Parser ---
def extract_text(file):
    text = ""
    try:
        if file.name.endswith(".pdf"):
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        elif file.name.endswith(".docx"):
            doc = docx.Document(file)
            for para in doc.paragraphs:
                text += para.text + "\n"
        elif file.name.endswith(".txt"):
            stringio = StringIO(file.getvalue().decode("utf-8"))
            text = stringio.read()
        elif file.name.endswith(".csv"):
            df = pd.read_csv(file)
            text = df.to_string() # Convert rows/cols into readable text
    except Exception as e:
        st.error(f"Error reading {file.name}: {str(e)}")
    return text

if uploaded_file and st.button("Process & Read Document"):
    with st.spinner("The AI is reading your document..."):
        # Extract text from file
        raw_text = extract_text(uploaded_file)
        
        if not raw_text.strip():
            st.warning("No text could be extracted from this document.")
            st.stop()
        
        # Split text into bite-sized chunks to fit LLM memory limits
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_text(raw_text)
        
        # Embed the text and store it in an AI-searchable Vector Database
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.vector_store = FAISS.from_texts(chunks, embeddings)
        
        st.success(f"Document '{uploaded_file.name}' analyzed successfully! You can now ask questions.")

# Helper function to format retrieved documents into a single context string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# --- STEP 3-6: Question & Answering System ---
if st.session_state.vector_store is not None:
    st.divider()
    st.markdown("### 2. Ask Questions")
    user_question = st.text_input("Ask any question about the uploaded document:")
    
    if user_question:
        with st.spinner("Searching for answers..."):
            # Initialize the Language Model (using Groq for speed and open source model)
            # Temperature = 0 ensures the most factual, deterministic answers
            llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
            
            # --- STRICT SYSTEM PROMPT ---
            # This prompt enforces rules 4, 5, and 6
            prompt_template = """You are a helpful AI document assistant. 
            Your job is to answer the user's question using ONLY the provided document context below.
            
            CRITICAL RULES:
            1. If the answer is not found in the Context provided, you must reply EXACTLY with: "The information is not available in the uploaded file."
            2. Do NOT use any outside knowledge or guess the answer.
            3. If the answer is in the document, explain it clearly and in simple language.
            
            Document Context:
            {context}
            
            Question: {question}
            
            Answer:
            """
            
            prompt = ChatPromptTemplate.from_template(prompt_template)
            
            # Set up the Retrieval Chain using LCEL (LangChain Expression Language)
            retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 4})
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            # Run the system
            answer = rag_chain.invoke(user_question)
            
            # Display results
            st.markdown("#### Answer:")
            st.info(answer)
