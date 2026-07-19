# --- Phase 1 imports ---
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Phase 2 imports ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def extract_text_from_pdf(pdf_path):
    """
    EXTRACT: Reads the PDF and grabs text page by page
    Returns a list of dictonaries containing the text and page numbers.
    """

    print(f"Loading {pdf_path}...")
    doc = fitz.open(pdf_path)
    pages_data = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text()

        if text.strip():
            pages_data.append({
                "text": text,
                "metadata": {
                    "page": page_num + 1,
                    "source": pdf_path
                }
            })

    print(f"Extracted {len(pages_data)} pages with text.")
    return pages_data


def chunk_documents(pages_data):
    """
    TRANSFORM: Splits the full page text into smaller, overlapping chunks
    so the AI doesn't get overwhelmed with too much context at once.
    """
    print("Chunking text...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    all_chunks = []
    for page in pages_data:
        chunks = text_splitter.split_text(page["text"])

        for chunk in chunks:
            all_chunks.append({
                "content": chunk,
                "metadata": page["metadata"],
            })

    print(f"Created {len(all_chunks)} chunks.")
    return all_chunks


def create_vector_db(chunks):
    """
    LOAD: Coverts text chunks into mathematical vectors and saves them to disk.
    """
    print("\nInitializing Embedding Model (This runs locally!)...")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print("Embedding chunks and saving to Vector Database (ChromaDB)...")

    vector_db = Chroma.from_texts(
        texts=[chunk["content"] for chunk in chunks],
        embedding=embeddings,
        metadatas=[chunk["metadata"] for chunk in chunks],
        persist_directory="./chroma_db"
    )

    print("Database created and saved successfully!.")
    return vector_db


if __name__ == "__main__":
    pdf_path = "/Users/aaverse/Developer/AI Engineer/AtlasChatbot/BikeManual/AtlasManual.pdf"
    extracted_pages = extract_text_from_pdf(pdf_path)

    extracted_chunks = chunk_documents(extracted_pages)

    db = create_vector_db(extracted_chunks)

    test_query = "What is the recommended tire pressure?"
    print(f"\n--- Testing Database Retrieval for: '{test_query}' ---")

    results = db.similarity_search(test_query, k=2)

    print("Top 2 result: " + str(results))
