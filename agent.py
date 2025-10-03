import os
from dotenv import load_dotenv
import requests
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.redis import RedisSaver

load_dotenv()

# --- Environment ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
REDIS_URL = os.getenv("REDIS_URL")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# --- Redis short-term memory ---
memory = RedisSaver(REDIS_URL)

# --- LLM Setup (Gemini) ---
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY
)

# --- Agent State ---
class AgentState(dict):
    question: str
    sources: list
    draft: str
    report: str

# --- Tools ---
def web_search(query: str, max_results: int = 3):
    """
    Web search using Serper.dev API (Google Search).
    """
    url = "https://google.serper.dev/search"
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": max_results}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("organic", [])[:max_results]:
            results.append({
                "url": item.get("link"),
                "snippet": item.get("snippet", "")[:500]
            })

        return results
    except Exception as e:
        return [{"url": "error", "snippet": f"Search error: {e}"}]

# --- LangGraph Nodes ---
def search_node(state: AgentState):
    """Search web for sources"""
    state["sources"] = web_search(state["question"])
    return state

def draft_node(state: AgentState):
    """Generate draft report from sources"""
    context = "\n\n".join([s["snippet"] for s in state["sources"]])
    draft = llm.invoke(
        f"You are a financial analyst. Based on these sources, "
        f"write a structured financial research draft with insights, "
        f"valuation, peer comparison, and recent 2-quarter performance.\n\n{context}"
    ).content
    state["draft"] = draft
    return state

def report_node(state: AgentState):
    """Finalize report with citations"""
    citations = "\n".join([f"- {s['url']}" for s in state["sources"] if s["url"] != "error"])
    final = f"## Report\n\n{state['draft']}\n\n### Sources\n{citations}"
    state["report"] = final
    return state

# --- Build Workflow Graph ---
workflow = StateGraph(AgentState)
workflow.add_node("search", search_node)
workflow.add_node("draft", draft_node)
workflow.add_node("report", report_node)
workflow.set_entry_point("search")
workflow.add_edge("search", "draft")
workflow.add_edge("draft", "report")
workflow.add_edge("report", END)

# Compile graph with Redis memory
graph = workflow.compile(checkpointer=memory)

#  --- Run Example with Redis Checkpoint ---
if __name__ == "__main__":
    user_id = "user_123"
    thread_id = "thread_finance"

    # --- Take dynamic input from user ---
    query = input("Enter your financial query: ")

    inputs = {"question": query}

    checkpoint_config = {
        "configurable": {
            "thread_id": user_id,
            "checkpoint_ns": "finance_research",
            "checkpoint_id": thread_id
        }
    }

    print("\n🔍 Running analysis... Please wait...\n")
    result = graph.invoke(inputs, config=checkpoint_config)

    # Output the final report
    print("\n===== FINAL REPORT =====\n")
    print(result["report"])