"""Settings read from YAML. A misspelt key is an error, never a silent default."""

import hashlib
import ipaddress
import json
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from .schemas import RetrieverKind


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChunkerSettings(_Strict):
    kind: Literal["fixed", "recursive", "semantic"]
    # all-MiniLM-L6-v2 cuts its input at 256 word pieces, so chunks stay well under that.
    size: int = Field(200, gt=0, le=200)
    overlap: int = Field(40, ge=0)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> Self:
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        return self


class EmbedderSettings(_Strict):
    model: str


class RetrieverSettings(_Strict):
    kind: RetrieverKind
    alpha: float = Field(0.5, ge=0, le=1)  # weight of the dense score in hybrid retrieval
    # What a passage gains in hybrid retrieval when its whole document scores well.
    document_weight: float = Field(0.0, ge=0, le=5)

    @model_serializer(mode="wrap")
    def _without_an_unused_weight(self, write: SerializerFunctionWrapHandler) -> dict:
        """Settings without the weight are written as before there was one. Their fingerprints
        stay the same then, so that results made earlier still count as made with them."""
        data = write(self)
        if not self.document_weight:
            data.pop("document_weight", None)
        return data


class RerankerSettings(_Strict):
    model: str | None = None
    pool: int = Field(20, gt=0)  # candidates handed to the reranker


def check_endpoint(base_url: str | None, api_key_env: str) -> None:
    """Refuse settings that would send the OpenAI key elsewhere, or OpenAI calls past the meter."""
    # One exact name each way: other variables hold OpenAI keys too, and Windows ignores case.
    if base_url is None:
        if api_key_env != "OPENAI_API_KEY":
            raise ValueError("without a base_url the call goes to OpenAI: use OPENAI_API_KEY")
        return
    url = base_url
    # The HTTP library rewrites other scripts' dots and letters, and may decode "%": a host
    # written that way would not be the one checked here.
    if not url.isascii() or "%" in url or "\\" in url:
        raise ValueError("llm.base_url must be plain ASCII, without % or backslashes")
    host = (urlsplit(url if "//" in url else f"//{url}").hostname or "").rstrip(".")
    if not host:
        raise ValueError("llm.base_url must be a server's address, or left out to use OpenAI")
    if host == "api.openai.com" or host.endswith(".api.openai.com"):
        raise ValueError(f"leave base_url out to use OpenAI, rather than naming {base_url}")
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"llm.base_url needs a scheme, as in http://{url.lstrip('/')}")
    if api_key_env != "LOCAL_LLM_API_KEY":
        raise ValueError(
            "with a base_url the key must come from LOCAL_LLM_API_KEY: OPENAI_API_KEY and other "
            "OpenAI keys are only ever sent to OpenAI"
        )


def is_hosted(base_url: str | None) -> bool:
    """Whether calls leave this computer and its own network, and so may be paid for.

    Only an address says for certain where a server is. A name other than localhost counts as
    hosted, because it could belong to anyone.
    """
    host = "" if base_url is None else (urlsplit(base_url).hostname or "").rstrip(".")
    if host == "localhost":
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return not (ip.is_loopback or ip.is_private)


class LLMSettings(_Strict):
    model: str
    base_url: str | None = None
    # The name of the variable, never the key itself.
    api_key_env: Literal["OPENAI_API_KEY", "LOCAL_LLM_API_KEY"] = "OPENAI_API_KEY"

    @field_validator("base_url")
    @classmethod
    def _stripped(cls, url: str | None) -> str | None:
        return None if url is None else url.strip()

    @model_validator(mode="before")
    @classmethod
    def _local_key_beside_a_base_url(cls, data: object) -> object:
        if isinstance(data, dict) and data.get("base_url") is not None:
            return {"api_key_env": "LOCAL_LLM_API_KEY", **data}
        return data

    @model_validator(mode="after")
    def _endpoint_is_safe(self) -> Self:
        check_endpoint(self.base_url, self.api_key_env)
        return self


class JudgeSettings(LLMSettings):
    """The model that scores answers. Nothing about where it runs is assumed."""

    base_url: str | None  # has to be written, even as null for OpenAI
    timeout_s: float = Field(300, gt=0)  # a large model on a small computer takes minutes
    # Sent to OpenAI only. Left out, the model's own default holds, which may be not to reason.
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] | None = None
    prompt: str = Field("answer_judge_v1.md", pattern=r"^\w[\w.-]*\.md$")  # a file of prompts/


class UsageSettings(_Strict):
    """How much the web page and scripts/serve.py may send to paid models, all questions together."""

    max_input_tokens: int = Field(ge=0)


class Settings(_Strict):
    chunker: ChunkerSettings
    embedder: EmbedderSettings
    retriever: RetrieverSettings
    reranker: RerankerSettings = RerankerSettings()
    llm: LLMSettings
    top_k: int = Field(5, gt=0)

    @model_validator(mode="after")
    def _pool_holds_top_k(self) -> Self:
        if self.reranker.model is not None and self.reranker.pool < self.top_k:
            raise ValueError(
                f"reranker.pool ({self.reranker.pool}) must be at least top_k ({self.top_k})"
            )
        return self

    def changed(self, **sections: dict) -> Self:
        """A checked copy with some values replaced, as in `changed(retriever={"kind": "bm25"})`."""
        data = self.model_dump()
        for section, values in sections.items():
            try:
                data[section] |= values
            except (KeyError, TypeError) as error:  # not there, or a single value
                raise ValueError(f"the settings have no section {section!r}") from error
        return type(self).model_validate(data)

    def index_key(self) -> str:
        """Identifies what a built index depends on; search-time settings can change freely."""
        built_from = {"chunker": self.chunker.model_dump(), "embedder": self.embedder.model_dump()}
        return hashlib.sha256(json.dumps(built_from, sort_keys=True).encode()).hexdigest()[:16]


def load_settings(path: Path) -> Settings:
    return Settings.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_judge_settings(path: Path) -> JudgeSettings:
    return JudgeSettings.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
