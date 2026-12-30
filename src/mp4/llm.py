"""LLM clients, and the meter that keeps hosted calls under a token cap.

Metering wraps the OpenAI client's own `create`, which Instructor calls once per attempt, so its
retries are counted and checked like any other call.
"""

import json
import os
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import instructor
from instructor.core.exceptions import (
    IncompleteOutputException,
    InstructorError,
    InstructorRetryException,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    OpenAI,
    OpenAIError,
)
from pydantic import BaseModel

from .base import BaseLLM
from .config import LLMSettings, check_endpoint, is_hosted
from .files import locked, retried

_TIMEOUT_S = 120  # long enough for a slow local model
_OPENAI_URL = "https://api.openai.com/v1"
# The request never left, so nothing can be billed. Named, not imported: these belong to
# whichever HTTP library the SDK is built on.
_NEVER_SENT = {"ConnectError", "ConnectTimeout", "PoolTimeout"}
_ONE_REQUEST = (400, 422)  # refusals that say nothing about the next request


class LLMError(Exception):
    """A model call failed. The message is fit to show to the person who asked.

    It may repeat what the server said, and so what was sent. `kind` never does, and is what a
    file that others will read should hold.
    """

    _KIND = "the model call failed"

    def __init__(self, message: str = "", kind: str | None = None):
        super().__init__(message)
        self.kind = kind or self._KIND


class BadReply(LLMError):
    """The model answered, but not with something usable. Another request may well succeed."""

    _KIND = "the model's reply could not be used"


class Refused(LLMError):
    """The server would not take this one request, as when a filter objects to its content."""

    _KIND = "the model server refused the request"


class MissingKey(LLMError):
    pass


class CapReached(Exception):
    """A call would take the hosted input tokens past the cap, so it was not sent."""


class MeterError(Exception):
    """The usage file cannot be read or saved, so spending cannot be kept track of."""


class UsageMeter:
    """Input and output tokens of each call, kept in a JSON file across restarts.

    Threads may share one meter, and processes may share one file: a lock file beside it keeps
    their counts apart. The room held for calls still running is known only to its own process.
    """

    def __init__(self, path: Path, max_input_tokens: int = 6_000_000):
        self.path = Path(path)
        self.max_input_tokens = max_input_tokens
        self._lock = threading.Lock()
        self.recorded_here = (0, 0)  # input and output tokens that this meter itself recorded
        self._in_flight = 0  # estimated input of calls that have not been recorded yet

    @property
    def input_tokens(self) -> int:
        with self._locked():
            return self._read()["input_tokens"]

    @property
    def tokens_left(self) -> int:
        return max(0, self.max_input_tokens - self.input_tokens)

    @property
    def output_tokens(self) -> int:
        with self._locked():
            return self._read()["output_tokens"]

    @contextmanager
    def reserve(self, estimate: int) -> Iterator[None]:
        """Hold room for a call while it runs; raise CapReached if there is none."""
        with self._locked():
            used = self._read()["input_tokens"] + self._in_flight
            if used >= self.max_input_tokens or used + estimate > self.max_input_tokens:
                raise CapReached(
                    f"the hosted input token cap is reached: {used:,} of "
                    f"{self.max_input_tokens:,} used, and this call may need {estimate:,} "
                    f"(counted in {self.path})"
                )
            self._in_flight += estimate
        try:
            yield
        finally:
            with self._lock:
                self._in_flight -= estimate

    def record(self, input_tokens: int, output_tokens: int) -> None:
        with self._locked():
            usage = self._read()
            usage["input_tokens"] += input_tokens
            usage["output_tokens"] += output_tokens
            usage["calls"].append([input_tokens, output_tokens])
            # Written aside and renamed, so an interrupted run cannot lose the earlier counts.
            partial = self.path.with_name(f"{self.path.name}.{os.getpid()}.partial")
            try:
                partial.write_text(json.dumps(usage), encoding="utf-8")
                retried(lambda: os.replace(partial, self.path))
            finally:
                partial.unlink(missing_ok=True)  # still there only if it was not saved
            before = self.recorded_here
            self.recorded_here = (before[0] + input_tokens, before[1] + output_tokens)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Alone with the file, among this process's threads and among processes."""
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with locked(self.path):
                    yield
        except OSError as error:
            raise MeterError(f"the usage file {self.path} cannot be used: {error}") from error

    def _read(self) -> dict:
        try:
            usage = json.loads(retried(lambda: self.path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return {"input_tokens": 0, "output_tokens": 0, "calls": []}
        except ValueError as error:  # starting again from zero would forget what was spent
            raise MeterError(f"the usage file {self.path} cannot be read: {error}") from error
        counts = ("input_tokens", "output_tokens")
        if not (
            isinstance(usage, dict)
            and all(type(usage.get(k)) is int and usage[k] >= 0 for k in counts)
            and isinstance(usage.get("calls"), list)
        ):
            raise MeterError(f"the usage file {self.path} does not hold token counts")
        return usage


def _estimate_tokens(request: dict) -> int:
    """An estimate of the input tokens, made to err high.

    A token covers at least a byte of text, so counting bytes is not below the text's tokens even
    for dense symbols; prose uses about a quarter of that. How the server frames and counts a
    request is its own affair, so this is still an estimate and not a guarantee.
    """
    sent = {k: request[k] for k in ("messages", "response_format") if k in request}
    return len(json.dumps(sent, ensure_ascii=False, default=str).encode())


def _spent(usage: object, estimate: int) -> tuple[int, int]:
    """The input and output tokens the server reported, or else the estimate.

    What a model writes while it reasons is part of `completion_tokens`.
    """
    reported = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
    return reported if all(type(n) is int for n in reported) else (estimate, 0)


class OpenAILLM(BaseLLM):
    """OpenAI, or with `base_url` set another server that speaks its API.

    Calls that leave this computer's network are metered, and cannot be made without a meter.
    `resends` is how often a local server is asked again when it fails or takes longer than
    `timeout_s`; hosted calls never are.

    `reasoning_effort` is sent to OpenAI only. Left out, the model's own default holds, which may
    be not to reason at all. A model that reasons is sent no temperature: the API can refuse both
    together.
    """

    def __init__(
        self,
        settings: LLMSettings,
        meter: UsageMeter | None,
        *,
        timeout_s: float = _TIMEOUT_S,
        resends: int = 2,
        reasoning_effort: str | None = None,
    ):
        # Checked here too: settings can be built without being validated.
        check_endpoint(settings.base_url, settings.api_key_env)
        openai = settings.base_url is None
        hosted = is_hosted(settings.base_url)
        if hosted and meter is None:
            raise ValueError("hosted calls need a usage meter")
        key = os.environ.get(settings.api_key_env)
        if not key:
            raise MissingKey(f"set the environment variable {settings.api_key_env} to the API key")
        if not openai and key.strip() == os.environ.get("OPENAI_API_KEY", "").strip():
            raise ValueError(
                f"{settings.api_key_env} holds the same as OPENAI_API_KEY, which is only ever "
                "sent to OpenAI: give the other server a key of its own"
            )
        self.settings = settings
        self.reasoning_effort = reasoning_effort if openai else None
        self.meter = meter if hosted else None
        self._key, self._timeout_s = key, timeout_s
        # A redirect would take the request, key and all, somewhere the settings did not name.
        elsewhere = {
            "event_hooks": {"request": [_send_only_our_headers(key)]},
            "follow_redirects": False,
        }
        client = OpenAI(
            api_key=key,
            http_client=DefaultHttpxClient(**({} if openai else elsewhere)),
            # Named, because the SDK would otherwise take OPENAI_BASE_URL from the environment.
            base_url=_OPENAI_URL if openai else settings.base_url,
            timeout=timeout_s,
            # The meter cannot see the SDK's own resends, and each may be billed.
            max_retries=0 if hosted else resends,
        )
        self._send = client.chat.completions.create
        client.chat.completions.create = self._create
        # OpenAI enforces the schema itself; JSON mode is what local servers commonly support.
        mode = instructor.Mode.JSON_SCHEMA if openai else instructor.Mode.JSON
        self._client = client
        self._instructor = instructor.from_openai(client, mode=mode)

    def generate(self, prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        with self._readable_errors():
            response = self._client.chat.completions.create(
                model=self.settings.model,
                messages=_messages(prompt, system_prompt),
                **self._options(temperature),
            )
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as error:
            raise BadReply("the model's reply did not have the expected form") from error
        if not isinstance(content, str) or not content:
            raise BadReply("the model's reply was empty")
        return content

    def structured[T: BaseModel](
        self,
        prompt: str,
        system_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
    ) -> T:
        with self._readable_errors():
            return self._instructor.chat.completions.create(
                model=self.settings.model,
                messages=_messages(prompt, system_prompt),
                response_model=response_model,
                max_retries=1,
                **self._options(temperature),
            )

    def _options(self, temperature: float | None) -> dict:
        effort = self.reasoning_effort
        options = {} if effort is None else {"reasoning_effort": effort}
        if temperature is not None and effort in (None, "none"):
            options["temperature"] = temperature
        return options

    def _create(self, **request):
        if self.meter is None:
            return self._send(**request)
        estimate = _estimate_tokens(request)
        with self.meter.reserve(estimate):
            usage, billable = None, True
            try:
                response = self._send(**request)
                # Read at once: Instructor later overwrites it with the total of all attempts.
                usage = getattr(response, "usage", None)
            except APIStatusError as error:
                status = error.status_code
                # A timeout, a conflict or a closed connection can follow work already done.
                billable = not 400 <= status < 500 or status in (408, 409, 499)
                raise
            except APIConnectionError as error:
                billable = type(error.__cause__).__name__ not in _NEVER_SENT
                raise
            finally:  # whatever else happened, Ctrl-C included, the server may have done the work
                if billable:
                    self.meter.record(*_spent(usage, estimate))
        return response

    @contextmanager
    def _readable_errors(self) -> Iterator[None]:
        try:
            yield
        # ValueError: a reply that claims to be JSON and is not.
        except (OpenAIError, InstructorError, ValueError) as error:
            cause = error
            # Instructor wraps whatever stopped it, the cap included.
            if isinstance(error, InstructorRetryException) and error.__cause__:
                cause = error.__cause__
            if isinstance(cause, CapReached | MeterError):
                raise cause from None
            # Everything else means that a reply came back and could not be read.
            failure, kind, said = BadReply, self._describe(cause), ""
            if isinstance(cause, APIStatusError):
                failure = Refused if cause.status_code in _ONE_REQUEST else LLMError
                said = f": {cause.message}".replace(self._key, "***")
            elif isinstance(cause, APIConnectionError):
                failure = LLMError
            raise failure(kind + said, kind) from error

    def _describe(self, error: BaseException) -> str:
        if isinstance(error, APITimeoutError):
            return f"the model did not answer in time ({self._timeout_s:g} s)"
        if isinstance(error, APIConnectionError):
            where = self.settings.base_url or "OpenAI"
            return f"could not reach the model server at {where}"
        if isinstance(error, APIStatusError):
            return f"the model server refused the request ({error.status_code})"
        if isinstance(error, IncompleteOutputException):
            return "the model's reply was cut off before it was complete"
        return "the model's reply did not have the expected form"


def _send_only_our_headers(key: str) -> Callable[[httpx.Request], None]:
    """A request hook that rebuilds the headers from what a server needs and nothing else.

    The SDK adds OPENAI_ORG_ID, OPENAI_PROJECT_ID and whatever OPENAI_CUSTOM_HEADERS holds, which
    may be a key, to every client it builds.
    """

    def rebuild(request: httpx.Request) -> None:
        request.headers = httpx.Headers(
            {
                "host": request.url.netloc.decode("ascii"),
                "content-length": str(len(request.content)),
                "content-type": "application/json",
                "accept": "application/json",
                "authorization": f"Bearer {key}",
            }
        )

    return rebuild


def _messages(prompt: str, system_prompt: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]


class FakeLLM(BaseLLM):
    """Offline stand-in: gives the replies in turn, and raises those that are exceptions."""

    def __init__(self, replies: list):
        self._replies = deque(replies)
        self.calls: list[tuple[str, str]] = []  # (prompt, system prompt)
        self.temperatures: list[float | None] = []  # of each call

    def generate(self, prompt: str, system_prompt: str, temperature: float | None = None) -> str:
        return self._next(prompt, system_prompt, temperature)

    def structured[T: BaseModel](
        self,
        prompt: str,
        system_prompt: str,
        response_model: type[T],
        temperature: float | None = None,
    ) -> T:
        return response_model.model_validate(self._next(prompt, system_prompt, temperature))

    def _next(self, prompt: str, system_prompt: str, temperature: float | None):
        self.calls.append((prompt, system_prompt))
        self.temperatures.append(temperature)
        if not self._replies:
            raise AssertionError(f"FakeLLM has no reply left for call {len(self.calls)}")
        reply = self._replies.popleft()
        if isinstance(reply, BaseException):
            raise reply
        return reply
