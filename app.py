import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma 
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# 1. Initialize the embedding model
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
persist_dir = "./chroma_db"

# 2. Load existing ChromaDB or create a new one from PDF
if os.path.exists(persist_dir) and os.listdir(persist_dir):
    print("Loading existing ChromaDB from disk...")
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
else:
    print("Creating new ChromaDB from PDF...")
    loader = PyPDFLoader("llm.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

# 3. Set up your MMR Retriever
mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 15,
        "lambda_mult": 0.5
    }
)

# 4. Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.0,
    max_retries=2,
)

# 5. Create the Strict RAG Prompt using PromptTemplate
prompt = PromptTemplate.from_template("""You are a helpful and precise AI assistant.
Answer the user's question based ONLY on the following context extracted from the PDF document.

Rules:
- If the answer is not present in the context, simply say: "I cannot find the answer to this in the provided document."
- Do NOT make up facts or use outside knowledge.
- Keep your answer clear, structured, and concise.

Context:
{context}

Question: {question}

Answer:""")

# Helper function to format retrieved Document objects into a single text string
def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

# 6. Connect Retriever + Prompt + Groq Model into a Chain
rag_chain = (
    {"context": mmr_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# 7. Run the complete RAG pipeline!
query = "What are the main advantages of the transformer architecture over RNN?"
print(f"\nAsking: {query}\n")

response = rag_chain.invoke(query)

print("=== GROQ RAG ANSWER ===")
print(response)
