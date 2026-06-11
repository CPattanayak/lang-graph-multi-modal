from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict
from typing import List
from langgraph.graph import StateGraph
from langchain_core.prompts import ChatPromptTemplate

router = APIRouter(prefix="/sentiment", tags=["Sentiment"])

class Message(BaseModel):
    role: str
    content: str

class RequestPayload(BaseModel):
    messages: List[Message]

class SentimentResponse(BaseModel):
    sentiment: str
    model_config = ConfigDict(
        json_schema_extra={"example": {"sentiment": "Positive"}}
    )

def build_graph(llm):
    class State(dict):
        messages: List[dict]
        sentiment: str

    graph = StateGraph(State)

    def analyze_sentiment(state: State) -> State:
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a sentiment analyzer. Categories: Positive, Negative, Neutral."),
            ("user", "Analyze sentiment: " + state["messages"][-1]["content"])
        ])
        response = llm.invoke(prompt.format_messages())
        state["sentiment"] = response.content.strip()
        return state

    graph.add_node("sentiment", analyze_sentiment)
    graph.set_entry_point("sentiment")
    graph.set_finish_point("sentiment")
    return graph.compile()

sentiment_graph = None

@router.post("/analyze", response_model=SentimentResponse)
def analyze(payload: RequestPayload):
    state = {"messages": [msg.dict() for msg in payload.messages], "sentiment": ""}
    result = sentiment_graph.invoke(state)
    return SentimentResponse(sentiment=result["sentiment"])
