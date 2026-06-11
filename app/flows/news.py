from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict
from typing import List
from langgraph.graph import StateGraph
from langchain_core.prompts import ChatPromptTemplate

router = APIRouter(prefix="/news", tags=["News"])

class Message(BaseModel):
    role: str
    content: str

class RequestPayload(BaseModel):
    messages: List[Message]
    model_config = ConfigDict(
        json_schema_extra={"example": {"messages": [{"role": "user", "content": "Show me Weather updates"}]}}
    )

class ResponsePayload(BaseModel):
    category: str
    headlines: List[str]
    model_config = ConfigDict(
        json_schema_extra={"example": {"category": "Weather", "headlines": ["Heavy rains expected in Mumbai"]}}
    )

def build_graph(llm):
    class State(dict):
        messages: List[dict]
        category: str
        headlines: List[str]

    graph = StateGraph(State)

    def classify_intent(state: State) -> State:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a classifier. Categories: Sports, Politics, Business, Entertainment, Weather, Technology."),
            ("user", "Classify this request: " + state["messages"][-1]["content"])
        ])
        response = llm.invoke(prompt.format_messages())
        state["category"] = response.content.strip()
        return state

    def fetch_headlines(state: State) -> State:
        prompt = f"Give me the top 10 latest {state['category']} news headlines."
        response = llm.invoke([{"role": "user", "content": prompt}])
        state["headlines"] = [line.strip() for line in response.content.split("\n") if line.strip()]
        return state

    graph.add_node("classify", classify_intent)
    graph.add_node("headlines", fetch_headlines)
    graph.set_entry_point("classify")
    graph.add_edge("classify", "headlines")
    graph.set_finish_point("headlines")

    return graph.compile()

news_graph = None

@router.post("/classify_and_fetch", response_model=ResponsePayload)
def classify_and_fetch(payload: RequestPayload):
    state = {"messages": [msg.dict() for msg in payload.messages], "category": "", "headlines": []}
    result = news_graph.invoke(state)
    return ResponsePayload(category=result["category"], headlines=result["headlines"])
