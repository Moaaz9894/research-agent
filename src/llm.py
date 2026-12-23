"""One place for the chat model call (structured output)."""
import os
from typing import TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def ask(system: str, user: str, schema: type[T]) -> T:
    load_dotenv()
    client = OpenAI(
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/",
        api_key=os.environ["AZURE_OPENAI_API_KEY"], max_retries=5)
    response = client.chat.completions.parse(
        model=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1-mini"),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=schema)
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError("The model returned no structured answer.")
    return parsed
