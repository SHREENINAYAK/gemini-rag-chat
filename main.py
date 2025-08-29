import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from dotenv import load_dotenv

from csv_utils import build_csv_index_from_files, load_csv_vector_store

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# ----------------- PDF Processing -----------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return splitter.split_text(text)

def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

# ----------------- Conversational Chain -----------------
def get_conversational_chain_with_memory(vector_store):
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    model = ChatGoogleGenerativeAI(model='gemini-2.0-flash', temperature=0.3)
    
    prompt_template = """
You are a helpful assistant.
Answer the question as detailed as possible from the provided context.
If the answer is not in the provided context, say "answer is not available in the context".
Use the conversation history to answer follow-ups.

Context:
{context}

Question:
{question}

Answer:
"""
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    chain = ConversationalRetrievalChain.from_llm(
        llm=model,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt}
    )
    return chain

# ----------------- User Input -----------------
def user_input(user_question):
    if st.session_state.memory_chain is None:
        st.warning("Please upload and process files first.")
        return
    response = st.session_state.memory_chain({"question": user_question})
    st.session_state.chat_history.append({"user": user_question, "bot": response["answer"]})

# ----------------- Main App -----------------
def main():
    st.set_page_config(page_title="Chat with PDF & CSV", layout="wide")

    # Initialize session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "memory_chain" not in st.session_state:
        st.session_state.memory_chain = None

    st.title("Chat with PDF & CSV using Gemini 💁")
    st.markdown("Upload your PDFs and CSVs and ask questions interactively!")

    tab1, tab2, tab3 = st.tabs(["PDFs", "CSVs", "Both"])

    pdf_docs, csv_docs = None, None
    with tab1:
        pdf_docs = st.file_uploader("Upload PDF files", accept_multiple_files=True, key="pdf_tab1")
        if pdf_docs:
            st.write("Uploaded PDFs:", [pdf.name for pdf in pdf_docs])

    with tab2:
        csv_docs = st.file_uploader("Upload CSV files", accept_multiple_files=True, type=["csv"], key="csv_tab2")
        if csv_docs:
            st.dataframe(csv_docs[0].read())

    with tab3:
        pdf_docs_tab = st.file_uploader("Upload PDF files", accept_multiple_files=True, key="pdf_tab3")
        csv_docs_tab = st.file_uploader("Upload CSV files", accept_multiple_files=True, type=["csv"], key="csv_tab3")
        if pdf_docs_tab: pdf_docs = pdf_docs_tab
        if csv_docs_tab: csv_docs = csv_docs_tab

    user_question = st.text_area("Ask a question from your files", placeholder="Type your question here...")

    if st.button("Submit & Process"):
        with st.spinner("Processing your files..."):
            # ---------------- Process PDFs ----------------
            vector_store = None
            if pdf_docs:
                raw_text = get_pdf_text(pdf_docs)
                chunks = get_text_chunks(raw_text)
                get_vector_store(chunks)
                embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
                vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
            
            # ---------------- Process CSVs ----------------
            if csv_docs:
                build_csv_index_from_files(csv_docs, index_dir="faiss_csv_index")
            
            # ---------------- Reset Memory ----------------
            if vector_store:
                st.session_state.memory_chain = get_conversational_chain_with_memory(vector_store)
            st.session_state.chat_history = []

        st.success("Processing complete ✅")

    if user_question:
        user_input(user_question)

    # ---------------- Display Chat History ----------------
    st.markdown("### Conversation")
    chat_container = st.container()
    with chat_container:
        for chat in st.session_state.chat_history[-10:]:
            st.markdown(f"**You:** {chat['user']}")
            st.markdown(f"**Bot:** {chat['bot']}")
    if st.button("Clear Conversation"):
        st.session_state.chat_history = []
        st.session_state.memory_chain = None

if __name__ == "__main__":
    main()
