"""Thin wrapper around the OpenAI chat-completions endpoint.

Every request uses seed 42, ``store: false`` and a JSON response. A response that
fails to parse or validate is retried (three attempts in all) with the invalid answer
and the validation error appended, so the model can correct itself. Rate limits (HTTP
429), server errors and dropped connections are retried with exponential backoff.
"""

import base64
import json
import os
import time
from pathlib import Path

import requests

from .prompts import RETRY_MESSAGE, SCHEMA_INSTRUCTION

API_URL = "https://api.openai.com/v1/chat/completions"


def png_data_url(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


class LLM:
    def __init__(self, model: str = "gpt-6-luna", timeout: int = 600):
        self.model = model
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"}

    def request_json(self, messages, schema, validator, *, schema_name=None, strict=True,
                     temperature=None, max_tokens, reasoning_effort="none"):
        """Return (parsed JSON, raw text, usage). ``strict`` uses a strict json_schema response
        format; otherwise JSON mode with the schema added as a second system message."""
        messages = list(messages)
        if strict:
            response_format = {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
        else:
            response_format = {"type": "json_object"}
            messages.insert(1, {"role": "system", "content": SCHEMA_INSTRUCTION
                                + json.dumps(schema, ensure_ascii=False, sort_keys=True)})
        payload = {"model": self.model, "messages": messages, "reasoning_effort": reasoning_effort, "seed": 42,
                   "max_completion_tokens": int(max_tokens), "response_format": response_format, "store": False}
        if temperature is not None:
            payload["temperature"] = float(temperature)
        error = None
        for _ in range(3):
            body = self.post(payload)
            raw = ""
            try:
                raw = str(body["choices"][0]["message"]["content"]).strip()
                parsed = json.loads(raw, strict=False)
                validator(parsed)
                return parsed, raw, body.get("usage") or {}
            except Exception as exc:  # the model answered but the answer was invalid
                error = exc
                payload["messages"] = [*messages, {"role": "assistant", "content": raw},
                                       {"role": "user", "content": RETRY_MESSAGE.format(error=exc)}]
        raise RuntimeError(f"No valid answer after 3 attempts: {error}")

    def post(self, payload, attempts: int = 6) -> dict:
        """The response body; rate limits, server errors and connection errors wait 5, 10, 20, 40, 80 s."""
        for attempt in range(attempts):
            try:
                response = requests.post(API_URL, headers=self.headers, json=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                error = exc
            else:
                if response.status_code == 200:
                    return response.json()
                error = RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
                if response.status_code != 429 and response.status_code < 500:
                    raise error
            if attempt < attempts - 1:
                time.sleep(5 * 2 ** attempt)
        raise RuntimeError(f"OpenAI request failed after {attempts} attempts: {error}")
