import os
from dotenv import load_dotenv # Highly recommended to load a .env file if you use one
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# Optional: Load .env file automatically if it exists in your project directory
load_dotenv()

# 1. API Configuration
# Replace these with your actual keys or rely on system environment variables
# Read API keys from environment variables
google_api_key = os.getenv("GOOGLE_API_KEY")
hf_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not google_api_key:
    print("[Warning] GOOGLE_API_KEY not set in environment.")
if not hf_api_token:
    print("[Warning] HUGGINGFACEHUB_API_TOKEN not set in environment.")

os.environ["GOOGLE_API_KEY"] = google_api_key
os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_api_token
def create_web_rag_pipeline(web_path: str):
    print("--- Ingesting and Processing web Document ---")
    
    # 2. Load web
    loader = WebBaseLoader(web_path)
    docs = loader.load()
    
    # 3. Split web (Optimized Strategy for webs)
    # Using the standard multi-page configuration for a reliable equilibrium
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    print(f"Document split into {len(splits)} chunks.")

    # 4. Generate Embeddings & Setup Vector Store via Hugging Face Hub
    print("--- Generating Embeddings & Storing in ChromaDB ---")
    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-mpnet-base-v2"
    )
    
    # In-memory vector store for processing the web
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # 5. Initialize Google Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2, max_retries=3)

    # 6. Define a Dynamic Prompt Template
    # You can customize this template to change how the LLM behaves
    prompt_template = """You are an expert AI assistant specialized in analyzing documents. 
Answer the question below using only the provided context. If the answer cannot be found in the context, 
politely state that you do not know. Do not make up facts.

Context:
{context}

Question: {question}

Answer:"""

    dynamic_prompt = ChatPromptTemplate.from_template(prompt_template)

    # 7. Helper to format retrieved documents for the prompt context
    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    # 8. Build the LCEL RAG Chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | dynamic_prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

# --- Execution Example ---
if __name__ == "__main__":
    # Specify the path to your target web document     
    web_document_path = "https://testguild.com/7-innovative-ai-test-automation-tools-future-third-wave/" 

    try:
        # Build the chain
        web_rag = create_web_rag_pipeline(web_document_path)
        
        # Query the RAG application dynamically from user input
        user_query = input("Enter your query: ").strip()
        print(f"\nUser Query: {user_query}")
        
        print("--- Fetching Answer ---")
        response = web_rag.invoke(user_query)
        
        print("\nLLM Response:")
        print(response)
        
    except FileNotFoundError:
        print(f"\n[Error]: Please place a valid web file at '{web_document_path}' to run the code.")