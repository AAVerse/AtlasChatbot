import os
from typing import List, TypedDict
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

from tools import retriever
from dotenv import load_dotenv
load_dotenv()

print("Initializing LLM...")
llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)


# Define the State
# TypedDict is concept that defines exact structure of the dictionary, like payload
class GraphState(TypedDict):
    question: str
    documents: List[str]
    is_relevant: bool
    final_answer: str


def retrieve_node(state: GraphState):
    """
    Node 1: Fetches documents from ChromaDB.
    """
    print("-> NODE: Retrieving Documents")
    question = state["question"]
    docs = retriever.invoke(question)

    doc_texts = [doc.page_content for doc in docs]
    return {"documents": doc_texts, "question": question}


def grade_documents_node(state: GraphState):
    """
    Node 2: Asks the LLM if the retrieved documents actually contain the answer. 
    """
    print("-> NODE: Grading Documents")
    question = state["question"]
    docs = state["documents"]

    # format all the chunks into a single string
    context = "\n\n".join(docs)

    # Ask LLLM to reply with strict yes or no
    prompt = PromptTemplate(
        template="""YYou are a grader assessing the relevance of a retrieved document to a user question.
        Here is the retrieved document: \n\n {context} \n\n
        Here is the user question: {question} \n
        
        INSTRUCTIONS:
        - If the user asks a troubleshooting or mechanical question, grade it 'yes' if the document contains ANY information about the parts involved (e.g., engine, brakes, chain).
        - Even if the document doesn't solve the specific problem, if it provides useful context about the bike, grade it 'yes'.
        - ONLY grade 'no' if the document is completely unrelated to bikes or the user's query.
        
        Answer strictly with 'yes' or 'no' and nothing else.""",
        input_variables=["context", "question"],
    )

    # Open questions
    chain = prompt | llm | StrOutputParser()
    score = chain.invoke(
        {"question": question, "context": context}).strip().lower()

    if "yes" in score:
        print(" Score: Relevant")
        return {"is_relevant": True}
    else:
        print(" Score: Not Relevant")
        return {"is_relevant": False}


def generate_node(state: GraphState):
    """
    Node 3A: Generates the answer based on the manual.
    """
    print("-> NODE: Generating Answer")
    question = state["question"]
    docs = state["documents"]

    context = "\n\n".join(docs)

    prompt = PromptTemplate(
        template="""You are an expert motorcycle mechanic and an assistant for a bike owner. 
        You have access to the following pieces of context retrieved from the bike's official manual:
        
        {context} 
        
        Question: {question} 
        
        INSTRUCTIONS:
        1. Always prioritize the provided manual context for specifications, maintenance schedules, and exact procedures.
        2. If the user asks a complex troubleshooting question (e.g., strange noises, weather-related issues) and the exact answer is NOT in the manual, you MUST use your general mechanical expertise to diagnose the issue and provide possible solutions.
        3. If you use your general knowledge, politely clarify to the user that while this specific scenario isn't covered in the manual, here is what is mechanically likely.
        4. Be helpful, structured, and prioritize rider safety.
        
        Answer:""",
        input_variables=["question", "context"]
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"question": question, "context": context})

    return {"final_answer": answer}


def reject_node(state: GraphState):
    """
    Node 3B: Fallback if the manual doesn't have the answer.
    """
    print("-> NODE: Rejecting (Not found in manual)")
    return {"final_answer": "I'm sorry, I couldn't find the answer to that in the bike manual."}


# Conditional Routing between nodes
def route_question(state: GraphState):
    """Reads the state and decides which node goes next."""
    if state["is_relevant"]:
        return "generate"
    return "reject"


workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade", grade_documents_node)
workflow.add_node("generate", generate_node)
workflow.add_node("reject", reject_node)

# Open questions
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade")

workflow.add_conditional_edges(
    "grade",
    route_question,
    {
        "generate": "generate",
        "reject": "reject",
    }
)

workflow.add_edge("generate", END)
workflow.add_edge("reject", END)

app_graph = workflow.compile()

if __name__ == "__main__":
    print("\n ---Testing relevant query---")
    inputs = {"question": "What is the recommended tire pressure?"}

    result = app_graph.invoke(inputs)
    print("\nFinal Answer: ")
    print(result["final_answer"])
