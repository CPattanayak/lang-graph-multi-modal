import os
from fastapi import FastAPI
from contextlib import asynccontextmanager
from langchain_openai import ChatOpenAI
from app.flows import news, sentiment

llm = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm
    llm = ChatOpenAI(
        model="mistralai/mistral-large-2512",
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1"
    )

    # Initialize graphs once per container
    news.news_graph = news.build_graph(llm)
    sentiment.sentiment_graph = sentiment.build_graph(llm)

    yield

    llm = None

app = FastAPI(title="Multi-Flow API", lifespan=lifespan)

# Register routers
app.include_router(news.router)
app.include_router(sentiment.router)
