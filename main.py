from fastapi import FastAPI, Request

from compressor import compress
from proxy import chat_completions

VERSION = "0.8.2"

app = FastAPI(
    title="INTOS Processor",
    version=VERSION,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "intos-processor",
        "version": VERSION,
    }


@app.post("/process")
async def process(request: Request):
    """
    Local/debug endpoint. Runs compression only and never calls an LLM.
    """
    data = await request.json()
    return compress(data)


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    """
    OpenAI-compatible Chat Completions gateway.
    """
    return await chat_completions(request)
