import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db_path = "./chroma_db"

if not os.path.exists(db_path):
    raise FileNotFoundError("ChromaDB not found. Please run ingest.py first.")


vector_db = Chroma(
    persist_directory=db_path,
    embedding_function=embeddings,
)

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

if __name__ == "__main__":
    print("\n--- Testing Vector Retriever Tool ---")

    manual_results = retriever.invoke("brake maintenance")
    print("Retrieved results \n" + str(manual_results))
