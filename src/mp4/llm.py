"""LLM clients, and the meter that keeps hosted calls under a token cap.

Metering wraps the OpenAI client's own `create`, which Instructor calls once per attempt, so its
retries are counted and checked like any other call.
"""

import json
import os
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import instructor
from instructor.core.exceptions import (
    IncompleteOutputException,
    InstructorError,
    InstructorRetryException,
)
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError
from pydantic import BaseModel

from .base import BaseLLM
from .config import LLMSettings

_TIMEOUT_S = 120  # long enough for a slow local model


class LLMError(Exception):
    """A model call failed. The message is fit to show to the person who asked."""


class MissingKey(LLMError):
    pass


class CapReached(Exception):
    """A call would take the hosted input tokens past the cap, so it was not sent."""


class UsageMeter:
    """Input and output tokens of each call, kept in a JSON file across restarts.

    Threads may share one meter. Separate processes writing at the same moment are not guarded.
    """

    def __init__(self, path: Path, max_input_tokens: int = 5_000_000):
        self.path = Path(path)
        self.max_input_tokens = max_input_tokens
        self._lock = threading.Lock()
        self._in_flight = 0  # estimated input of calls that have not been recorded yet

    @property
    def input_tokens(self) -> int:
        return self._read()["input_tokens"]

    @property
    def output_tokens(self) -> int:
        return self._read()["output_tokens"]

    @contextmanager
    def reserve(self, estimate: int) -> Iterator[None]:
        """Hold room for a call while it runs; raise CapReached if there is none."""
        with self._lock:
            used = self._read()["input_tokens"] + self._in_flight
            if used >= self.max_input_tokens or used + estimate > self.max_input_tokens:
                raise CapReached(
                    f"the hosted input token cap is reached: {used:,} of "
                    f"{self.max_input_tokens:,} used, and this call needs about {estimate:,} "
                    f"(counted in {self.path})"
                )
            self._in_flight += estimate
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= estimate

    def record(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            usage = self._read()
            usage["input_tokens"] += input_tokens
            usage["output_tokens"] += output_tokens
            usage["calls"].append([input_tokens, output_tokens])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Written aside and renamed, so an interrupted run cannot lose the earlier counts.
            partial = self.path.with_name(f"{self.path.name}.{os.getpid()}.partial")
            partial.write_text(json.dumps(usage), encoding="utf-8")
            partial.replace(self.path)

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"input_tokens": 0, "output_tokens": 0, "calls": []}
        except ValueError as error:  # starting again from zero would forget what was spent
            raise ValueError(f"the usage file {self.path} cannot be read: {error}") from error


def _estimate_tokens(request: dict) -> int:
    """A rough upper figure: English runs near 4 bytes a token, other scripts near 3."""
    sent = {k: request[k] for k in ("messages", "response_format") if k in request}
    return len(json.dumps(sent, ensure_ascii=False, default=str).encode()) // 3


class OpenAILLM(BaseLLM):
    """OpenAI, or with `base_url` set a local server that speaks its API.

    Only OpenAI calls are metered, and they cannot be made without a meter.
    """

    def __init__(self, settings: LLMSettings, meter: UsageMeter | None):
        hosted = settings.base_url is None
        if hosted and meter is None:
            raise ValueError("hosted calls need a usage meter")
        key = os.environ.get(settings.api_key_env)
        if not key:
            raise MissingKey(f"set the environment variable {settings.api_key_env} to the API key")
        self.settings = settings
        self.meter = meter if hosted else None
        self._key = key
        client = OpenAI(
            api_key=key,
            base_url=settings.base_url,
            timeout=_TIMEOUT_S,
            # The meter cannot see the SDK's own resends, and each may be billed.
            max_retries=0 if hosted else 2,
        )
        self._send = client.chat.completions.create
        client.chat.completions.create = self._create
        # OpenAI enforces the schema itself; JSON mode is what local servers commonly support.
        mode = instructor.Mode.JSON_SCHEMA if hosted else instructor.Mode.JSON
        self._client = client
        self._instructor = instructor.from_openai(client, mode=mode)

    def generate(self, prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        options = {} if temperature is None else {"temperature": temperature}
        with self._readable_errors():
            response = self._client.chat.completions.create(
                model=self.settings.model,
                messages=_messages(prompt, system_prompt),
                **options,
            )
        content = response.choices[0].message.content
        if not content:
            raise LLMError("the model's reply was empty")
        return content

    def structured[T: BaseModel](
        self, prompt: str, system_prompt: str, response_model: type[T]
    ) -> T:
        with self._readable_errors():
            return self._instructor.chat.completions.create(
                model=self.settings.model,
                messages=_messages(prompt, system_prompt),
                response_model=response_model,
                max_retries=1,
            )

    def _create(self, **request):
        if self.meter is None:
            return self._send(**request)
        estimate = _estimate_tokens(request)
        with self.meter.reserve(estimate):
            try:
                response = self._send(**request)
            except APITimeoutError:
                self.meter.record(estimate, 0)  # the server may have done the work
                raise
            # Read at once: Instructor later overwrites this with the total of all attempts.
            if usage := response.usage:
                self.meter.record(usage.prompt_tokens, usage.completion_tokens)
            else:
                self.meter.record(estimate, 0)
        return response

    @contextmanager
    def _readable_errors(self) -> Iterator[None]:
        try:
            yield
        except (OpenAIError, InstructorError) as error:
            cause = error
            # Instructor wraps whatever stopped it, the cap included.
            if isinstance(error, InstructorRetryException) and error.__cause__:
                cause = error.__cause__
            if isinstance(cause, CapReached):
                raise cause from None
            raise LLMError(self._describe(cause).replace(self._key, "***")) from error

    def _describe(self, error: BaseException) -> str:
        if isinstance(error, APITimeoutError):
            return f"the model did not answer in time ({_TIMEOUT_S} s)"
        if isinstance(error, APIConnectionError):
            where = self.settings.base_url or "OpenAI"
            return f"could not reach the model server at {where}"
        if isinstance(error, APIStatusError):
            return f"the model server refused the request ({error.status_code}): {error.message}"
        if isinstance(error, IncompleteOutputException):
            return "the model's reply was cut off before it was complete"
        return "the model's reply did not have the expected form"


def _messages(prompt: str, system_prompt: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]


class FakeLLM(BaseLLM):
    """Offline stand-in: gives the replies in turn, and raises those that are exceptions."""

    def __init__(self, replies: list):
        self._replies = deque(replies)
        self.calls: list[tuple[str, str]] = []  # (prompt, system prompt)

    def generate(self, prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        return self._next(prompt, system_prompt)

    def structured[T: BaseModel](
        self, prompt: str, system_prompt: str, response_model: type[T]
    ) -> T:
        return response_model.model_validate(self._next(prompt, system_prompt))

    def _next(self, prompt: str, system_prompt: str):
        self.calls.append((prompt, system_prompt))
        if not self._replies:
            raise AssertionError(f"FakeLLM has no reply left for call {len(self.calls)}")
        reply = self._replies.popleft()
        if isinstance(reply, BaseException):
            raise reply
        return reply
