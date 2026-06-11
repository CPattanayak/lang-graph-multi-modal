import modal

app = modal.App("langgraph-multi-app")

image = (
    modal.Image.debian_slim()
    .pip_install("fastapi", "uvicorn", "langgraph", "langchain-core", "langchain-openai", "pydantic")
    .add_local_python_source("app")
)

@app.function(
    image=image,
    secrets=[modal.Secret.from_name("openrouter-secret")]
)
@modal.asgi_app()
def fastapi_app():
   from app.main import app
   return app