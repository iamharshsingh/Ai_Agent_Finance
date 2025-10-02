import os
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.redis import RedisSaver

load_dotenv()

# --- Environment ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
REDIS_URL = os.getenv("REDIS_URL")

# --- Redis short-term memory ---
memory = RedisSaver(REDIS_URL)

# --- LLM Setup ---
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
    Dummy web search function.
    Replace with Tavily/Serper/Brave API for production.
    """
    urls = [
        "https://www.moneycontrol.com/news/business/stocks/hdfc-bank-financial-results-12345.html",
        "https://economictimes.indiatimes.com/markets/hdfc-bank-analysis"
    ][:max_results]

    results = []
    for url in urls:
        try:
            r = requests.get(url, timeout=5)
            soup = BeautifulSoup(r.text, "html.parser")
            snippet = soup.text[:500]  # first 500 chars
            results.append({"url": url, "snippet": snippet})
        except Exception as e:
            results.append({"url": url, "snippet": f"Error: {e}"})
    return results

# --- LangGraph Nodes ---
def search_node(state: AgentState):
    """Search web for sources"""
    state["sources"] = web_search(state["question"])
    return state

def draft_node(state: AgentState):
    """Generate draft report from sources"""
    context = "\n\n".join([s["snippet"] for s in state["sources"]])
    draft = llm.invoke(
        f"Based on these sources, draft a financial analysis report:\n\n{context}"
    ).content
    state["draft"] = draft
    return state

def report_node(state: AgentState):
    """Finalize report with citations"""
    citations = "\n".join([f"- {s['url']}" for s in state["sources"]])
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

# --- Run Example with Redis Checkpoint ---
if __name__ == "__main__":
    user_id = "user_123"
    thread_id = "thread_hdfc_q2"

    inputs = {"question": "Is HDFC Bank undervalued vs peers in last 2 quarters?"}

    # Corrected checkpointer configuration
    checkpoint_config = {
        "configurable": {
            "thread_id": user_id,
            "checkpoint_ns": "finance_research",
            "checkpoint_id": thread_id
        }
    }

    # Invoke the graph with the corrected configuration
    result = graph.invoke(inputs, checkpoint_config)

    # Output the final report
    print(result["report"])
