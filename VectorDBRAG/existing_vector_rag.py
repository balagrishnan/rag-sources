import warnings
# Silence the langchain-community sunset warning safely
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
from dotenv import load_dotenv # Highly recommended to load a .env file if you use one
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# CORRECT IMPORTS: Pulled from the new langchain_classic namespace
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Optional: Load .env file automatically if it exists in your project directory
load_dotenv()


# Read API keys from environment variables
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    print("[Warning] GOOGLE_API_KEY not set in environment.")

os.environ["GOOGLE_API_KEY"] = google_api_key
# Make sure you provide your actual text path or create a temporary one
TEXT_PATH = "your_file.txt" 
if not os.path.exists(TEXT_PATH):
    with open(TEXT_PATH, "w", encoding="utf-8") as f:
        f.write("Python is an amazing high-level programming language used heavily in AI.")

# 1. Load the document
loader = TextLoader(TEXT_PATH, encoding="utf-8")
docs = loader.load()

# 2. Initialize the embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# 3. Split your scraped documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 4. Connect and load the chunks into the Chroma Vector Database
vector_store = Chroma.from_documents(
    documents=splits, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)
print("Database connected and populated successfully!")

# 5. Turn the database into a retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 6. Set up your Gemini LLM with retry configurations to handle 429 quota exhaustion
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    max_retries=6
)

# 7. Create the prompt template
system_prompt = (
    "Use the given pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know.\n\n"
    "Context:\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# 8. Link them all together into a classic RAG chain
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 9. Run the test query
try:
    response = rag_chain.invoke({"input": "What did the document say about Python?"})
    print("\n--- Answer ---")
    print(response["answer"])
except Exception as e:
    print(f"\nExecution error: {e}")