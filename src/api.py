from typing import Literal

from fastapi import FastAPI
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


@app.get("/")
def read_root():
    return "Hello, World!"


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    result = AskResponse(**answer(body.question, mode=body.mode))
    return result

