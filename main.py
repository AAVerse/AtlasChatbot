from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from graph import app_graph

app = FastAPI(
    title="Atlas Chatbot",
    description="Chatbot for my Atlas",
    version="1.0.0"
)


class ChatRequest(BaseModel):
    query: str


@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    print(f"Received query: {request.query}")

    initial_State = {
        "question": request.query,
        "documents": [],
        "is_relevant": False,
        "final_answer": ""
    }

    result = app_graph.invoke(initial_State)

    return {"response": result["final_answer"]}

if __name__ == "__main__":
    print("Starting API Server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
