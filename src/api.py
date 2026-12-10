from typing import Literal

import anthropic
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from answer import answer

app = FastAPI()


class AskRequest(BaseModel):
    question: str
    mode: Literal["vector", "bm25", "hybrid"] = "vector"


class AskResponse(BaseModel):
    answer: str
    query: str
    retrieved: list[str]
    context: list[str]
    cited: list[str]
    not_retrieved: list[str]
    input_tokens: int
    output_tokens: int
    translate_input_tokens: int
    translate_output_tokens: int
    seconds: float


@app.get("/")
def read_root():
    return "Hello, World!"


@app.exception_handler(anthropic.APIError)
async def upstream_error(request: Request, exc: anthropic.APIError) -> JSONResponse:
    if isinstance(exc, anthropic.APITimeoutError):
        return JSONResponse({"detail": "Claude timed out"}, status_code=504)
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code in (429, 503, 529):
        retry_after = exc.response.headers.get("retry-after", "10")
        return JSONResponse({"detail": "Claude is busy"}, status_code=503, headers={"Retry-After": retry_after})
    return JSONResponse({"detail": "Claude request failed"}, status_code=502)


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse:
    return AskResponse(**await answer(body.question, mode=body.mode))

