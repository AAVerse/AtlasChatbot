# Atlas Chatbot

Atlas Chatbot is a local knowledge assistant built for an Atlas bike manual. It ingests the manual PDF, converts text into embeddings with ChromaDB, and exposes a FastAPI endpoint that answers questions using a LangChain workflow and Groq LLM.

## Project Structure

- `main.py` - FastAPI backend exposing `/chat` for user queries.
- `graph.py` - LangGraph workflow that retrieves documents, grades relevance, and generates final answers.
- `ingest.py` - PDF ingestion pipeline: extracts text from `BikeManual/AtlasManual.pdf`, chunks it, builds a Chroma vector database, and persists it to `./chroma_db`.
- `tools.py` - Retriever helper that loads the persisted ChromaDB and prepares a retriever.
- `ui.py` - Streamlit chat UI that sends user questions to the FastAPI backend.
- `BikeManual/` - contains the bike manual PDF used for ingestion.
- `chroma_db/` - persisted Chroma vector database storage.

## Requirements

- Python 3.11+ (recommended)
- `venv` or another virtual environment

Python dependencies include:

- fastapi
- uvicorn
- streamlit
- requests
- python-dotenv
- pymupdf
- langchain_text_splitters
- langchain_huggingface
- langchain_chroma
- langchain_groq
- langchain_core
- langgraph

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install fastapi uvicorn streamlit requests python-dotenv pymupdf langchain_text_splitters langchain_huggingface langchain_chroma langchain_groq langchain_core langgraph
```

3. Create a `.env` file with your Groq API key:

```bash
echo "GROQ_API_KEY=your_api_key_here" > .env
```

> Note: Do not commit `.env` or API keys to source control.

## Ingest the Manual

Run `ingest.py` to process the `BikeManual/AtlasManual.pdf` file and build the vector database in `./chroma_db`:

```bash
python ingest.py
```

If your manual PDF is in a different location, update the `pdf_path` variable in `ingest.py` first.

## Run the API Server

Start the FastAPI backend:

```bash
python main.py
```

The API listens on `http://127.0.0.1:8000` and exposes a POST endpoint:

- `POST /chat`
- JSON payload: `{ "query": "Your question" }`

## Run the Streamlit UI

Open the UI in a separate terminal:

```bash
streamlit run ui.py
```

Then go to the local Streamlit URL shown in the terminal to chat with the bike assistant.

## Example Usage

1. Ingest the manual.
2. Start `python main.py`.
3. Start `streamlit run ui.py`.
4. Ask a question such as:

- "What is the recommended tire pressure?"
- "How often should I service the brakes?"
- "How do I prepare the bike for winter riding?"

## Notes

- `graph.py` uses Groq LLM via `ChatGroq` and requires `GROQ_API_KEY`.
- `tools.py` expects `./chroma_db` to exist and raises an error if it is missing.
- The workflow is designed to first validate retrieved documents for relevance before generating an answer.

## Troubleshooting

- If the API fails to start, confirm your environment is activated and dependencies are installed.
- If the UI cannot connect, verify `main.py` is running and the endpoint URL in `ui.py` matches the backend.
- If `chroma_db` is missing, rerun `python ingest.py`.
