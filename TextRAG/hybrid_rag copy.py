import os
from dotenv import load_dotenv # Highly recommended to load a .env file if you use one
# Modern LangChain updates: No more langchain_community for vector stores or core chains
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpointEmbeddings

# Core chain building components
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Optional: Load .env file automatically if it exists in your project directory
load_dotenv()

# ==========================================
# 1. PROVIDE YOUR SECURE API KEYS
# ==========================================
# Read API keys from environment variables
google_api_key = os.getenv("GOOGLE_API_KEY")
hf_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not google_api_key:
    print("[Warning] GOOGLE_API_KEY not set in environment.")
if not hf_api_token:
    print("[Warning] HUGGINGFACEHUB_API_TOKEN not set in environment.")
    
os.environ["GOOGLE_API_KEY"] = google_api_key
os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_api_token
# ==========================================
# 2. DOCUMENT INGESTION (Using raw Document objects directly)
# ==========================================
print("Loading data...")
sample_text = """
The remote work allowance for employees in 2026 is capped at $1,200 annually. 
This budget can be used to purchase ergonomic chairs, desk monitors, or keyboard setups. 
Expense claims must be submitted via the internal Portal (HR-Direct) before December 15th.
"""

# Wrapping directly in a Document object removes the need for old text loaders
raw_documents = [Document(page_content=sample_text, metadata={"source": "company_policy"})]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
docs = text_splitter.split_documents(raw_documents)

# ==========================================
# 3. REMOTE HUGGING FACE EMBEDDINGS
# ==========================================
print("Generating document embeddings via Hugging Face Hub...")
embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction"
)

# Using modern langchain_chroma syntax
vector_store = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# ==========================================
# 4. REMOTE GOOGLE GEMINI LLM
# ==========================================
print("Initializing Google Gemini model...")
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash", 
    temperature=0.2
)

# ==========================================
# 5. CONTEXTUAL ASSEMBLY CHAIN
# ==========================================
system_prompt = (
    "You are an expert HR assistant. Answer the question using ONLY the following pieces of "
    "retrieved internal text context. If you cannot find the answer, state that you do not "
    "have access to that information.\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Assemble using modern clean paths
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# ==========================================
# 6. RUN THE INQUIRY
# ==========================================
query = "What is the maximum allowance for remote work setups?"
print(f"\nSending Query: '{query}'")

response = rag_chain.invoke({"input": query})

print("\n--- Answer from Gemini ---")
print(response["answer"])