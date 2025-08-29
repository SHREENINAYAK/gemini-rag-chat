Chat with PDF & CSV using Gemini

===============================================

This project is a Streamlit application that allows you to chat with your PDF and CSV files interactively. It uses:

Google Gemini API (via langchain_google_genai) for embeddings and conversation.

FAISS for vector search and retrieval.

LangChain for managing conversational chains with memory.

PyPDF2 for PDF text extraction.

Upload your PDFs and/or CSVs, and ask questions. The app retrieves relevant information and generates detailed answers using Gemini.

--> Features

Upload and process multiple PDFs.

Upload and process multiple CSVs.

Automatic text splitting, chunking, and embedding generation.

Conversational memory for contextual follow-ups.

Uses FAISS as a local vector store for efficient retrieval.

Powered by Google’s Gemini (Generative AI) models.

-->Installation

Clone this repository
Create a virtual environment
Install dependencies
Setup Environment Variables
Create a .env file in the root folder.
Add your Google API key:

-->Run the App
streamlit run app.py



-->How It Works

PDF Upload

    Extracts text using PyPDF2.

    Splits text into chunks using RecursiveCharacterTextSplitter.

    Creates embeddings with Gemini.

    Stores embeddings in a FAISS vector index.

CSV Upload

    Builds a FAISS index from CSV data using csv_utils.py.

Conversational Chain

    Uses LangChain’s ConversationalRetrievalChain with ChatGoogleGenerativeAI.

    Maintains context with ConversationBufferMemory.

User Interaction

    Ask questions via a text box.

    The app retrieves the most relevant chunks and generates an answer.

    Conversation history is displayed and can be cleared.


Dependencies
streamlit
langchain
langchain-google-genai
PyPDF2
faiss-cpu
python-dotenv
