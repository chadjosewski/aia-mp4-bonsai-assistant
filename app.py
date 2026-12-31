"""Ask questions of the book, or of your own PDFs, on a web page.

uv run streamlit run app.py

Text from passages, answers and file names is untrusted: it is shown with st.text only, which reads
neither Markdown nor HTML. What the page says about a failure is written here, because the errors'
own messages can hold local paths; those go to the terminal.
"""

import copy
import hashlib
import logging
import os
import re
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import pymupdf
import streamlit as st
import yaml

from mp4.answer import AnswerError, answer
from mp4.asking import SettingsError, default_setup_file, load_setup, token_limit
from mp4.config import Settings, is_hosted
from mp4.llm import CapReached, LLMError, MeterError, MissingKey, OpenAILLM, UsageMeter
from mp4.pipeline import IndexMismatch, IngestError, Pipeline
from mp4.registry import has_hosted_reranker, has_llm_reranker
from mp4.rerank import RerankError
from mp4.schemas import Chunk, QAResponse

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "config" / "book.yaml"
PAPERS = ROOT / "data" / "papers"
SAMPLE = ROOT / "data" / "sample"
INDICES = ROOT / "cache" / "indices"
UPLOADS = ROOT / "cache" / "uploads"
USAGE_FILE = ROOT / "local" / "usage.json"  # what this page and scripts/serve.py have sent
LIMIT_FILE = ROOT / "config" / "usage.yaml"  # how much they may send

MAX_MB = 20
MAX_FILES = 10
MAX_NAME_BYTES = 200  # of an upload without ".pdf"; a disk may allow 255 for the whole name
MAX_QUESTION = 500  # characters
MOST_PASSAGES = 20
NOT_SENT = "Your question was not sent. To send it, ask it again."
STILL_BUSY = (
    "Your new question was not sent, because the last one was still being answered. To send it, "
    "ask it again."
)

CHUNKERS = {
    "fixed": "Into equal lengths",
    "recursive": "At paragraphs and sentences",
    "semantic": "Where the topic changes",
}
RETRIEVERS = {
    "dense": "By meaning",
    "bm25": "By matching words",
    "hybrid": "By meaning and words",
}
EMBEDDERS = {
    "all-MiniLM-L6-v2": "MiniLM (smaller, faster)",
    "all-mpnet-base-v2": "MPNet (larger, slower)",
}
# A long printed line that stops in mid-sentence. Lists, headings and code keep their line breaks.
_WRAPPED = re.compile(r"(?m)^(.{59,}[\w,])\n(?=[a-z])")
_WINDOWS_DEVICE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)

log = logging.getLogger("mp4.app")
# Instructor logs each failed call; the failure is already reported here.
logging.getLogger("instructor").setLevel(logging.CRITICAL)


class Unusable(Exception):
    """The page cannot go on. The message is written for the reader."""


@dataclass
class Collection:
    """PDFs that are searched together: the book, or one visitor's uploads."""

    pipeline: Pipeline | None
    titles: dict[str, str] = field(default_factory=dict)  # file name -> chapter
    skipped: dict[str, str] = field(default_factory=dict)  # file name -> why


@dataclass
class Asked:
    """One question with what came of it, in one object so that they cannot be mixed up.

    Streamlit draws the page again, in another thread, as soon as anything on it changes, and stops
    the run before at its next use of Streamlit. So a run claims the question, and answers it without
    using Streamlit; any later run waits for `done` instead of paying for the answer again.

    Only a run that Ask started may claim. Any other run that finds a question unclaimed withdraws
    it: the run that should have sent it failed or was stopped, and a change of settings is no wish
    to pay.
    """

    question: str
    claim: threading.Lock = field(default_factory=threading.Lock)  # taken once, never released
    done: threading.Event = field(default_factory=threading.Event)
    response: QAResponse | None = None
    passages: list[Chunk] | None = None  # found when no answer could be written
    problem: str | None = None


# --- Settings and the book


@dataclass(frozen=True)
class Book:
    title: str
    author: str
    url: str
    licence: str
    licence_url: str
    code_licence: str
    edition: str  # the one that `chapters` fits
    chapters: dict[str, str]  # file name -> address below `url`


def shown(path: Path) -> str:
    """How the page names a file of its own: without this computer's folders."""
    return path.relative_to(ROOT).as_posix()


def read_settings[T](read: Callable[[Path], T], path: Path) -> T:
    try:
        return read(path)
    except SettingsError as error:
        log.exception("the page cannot use its settings")
        raise Unusable(
            f"{shown(path)} {error.plain}."
            if error.plain
            else f"The settings in {shown(path)} cannot be used. The terminal window says why."
        ) from error


def default_settings() -> Settings:
    return read_settings(load_setup, default_setup_file(ROOT / "config"))


def lacks_ranking_key(settings: Settings) -> bool:
    """Whether a GPT model should order the passages and cannot. Search works without it."""
    return has_llm_reranker(settings) and not os.environ.get("OPENAI_API_KEY")


def edition_of(folder: Path) -> str | None:
    try:
        notice = (folder / "NOTICE.md").read_text(encoding="utf-8")
    except OSError:
        return None
    found = re.search(r"version (v\d+(?:\.\d+)*)", notice)
    return found[1] if found else None


@st.cache_resource(show_spinner=False)
def shared_meter(path: str) -> UsageMeter:
    """One for all visitors: only a shared meter knows of the calls that are still running."""
    return UsageMeter(Path(path))


def usage_meter() -> UsageMeter:
    """The meter with the limit as it is now, so that raising it needs no restart.

    It stays the same meter, because the ranking model of an index that is open keeps it.
    """
    meter = shared_meter(str(USAGE_FILE))
    meter.max_input_tokens = read_settings(token_limit, LIMIT_FILE)
    return meter


@st.cache_resource
def index_lock() -> threading.Lock:
    """Two visitors may need the same index folder at once."""
    return threading.Lock()


@st.cache_resource(max_entries=4, show_spinner=False)
def open_book(
    folder: str,
    files: tuple[tuple[str, int, int], ...],
    index: str,
    settings_json: str,
    _meter: UsageMeter,
) -> Collection:
    """The book's index, built if there is none that fits. `files` makes a changed book a new one."""
    settings = Settings.model_validate_json(settings_json)
    paths = [Path(folder) / name for name, _, _ in files]
    skipped: dict[str, str] = {}
    with index_lock():
        try:
            pipeline = Pipeline.load(Path(index), settings, _meter)
            indexed = {chunk.metadata["source"] for chunk in pipeline.chunks}
            late = "it was left out when the search index was built."
            skipped = {p.name: late for p in paths if p.name not in indexed}
        except (FileNotFoundError, IndexMismatch, ValueError) as error:
            log.info("building the index: %s", error)
            pipeline, report = Pipeline.ingest(paths, settings, meter=_meter)
            pipeline.save(Path(index))
            skipped = {name: plain_reason(reason) for name, reason in report.skipped.items()}
    return Collection(pipeline, {p.name: _title(p) for p in paths}, skipped)


def _title(path: Path) -> str:
    try:
        with pymupdf.open(path) as pdf:
            return (pdf.metadata or {}).get("title") or path.stem
    except Exception:  # noqa: BLE001 - MuPDF raises several unrelated types for damaged files
        return path.stem


def book_collection(folder: Path, settings: Settings, meter: UsageMeter) -> Collection:
    paths = sorted(p for p in folder.glob("*.pdf") if p.is_file())
    stats = [(p.name, p.stat()) for p in paths]
    files = tuple((name, s.st_size, s.st_mtime_ns) for name, s in stats)
    content = hashlib.sha256(repr(files).encode()).hexdigest()[:12]
    index = INDICES / f"app-{settings.index_key()}-{content}"
    needed = ["index.json"] if settings.retriever.kind == "bm25" else ["index.json", "vectors.npy"]
    building = not all((index / name).is_file() for name in needed)
    message = (
        "Building the search index for these settings. The first time can take several minutes."
        if building
        else "Opening the search index."
    )
    with st.spinner(message):
        return open_book(str(folder), files, str(index), settings.model_dump_json(), meter)


# --- Uploads


@st.cache_resource(scope="session", show_spinner=False, on_release=lambda f: remove_folder(f))
def upload_folder(uploads: str, visit: str) -> Path:
    """This visit's own folder, removed when the visit ends."""
    folder = Path(uploads) / visit
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def remove_folder(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)


def safe_name(name: str, taken: set[str]) -> str:
    """A file name that is safe on any system and differs from those in `taken`, which it joins."""
    stem = re.sub(r"\.pdf$", "", re.split(r"[/\\]", name)[-1], flags=re.IGNORECASE)
    stem = re.sub(r"[^\w .()-]+", "_", stem)[:80]
    stem = stem.encode()[:MAX_NAME_BYTES].decode(errors="ignore").strip(" .") or "file"
    if _WINDOWS_DEVICE.match(stem):
        stem = f"_{stem}"
    unique, number = f"{stem}.pdf", 1
    while unique.casefold() in taken:
        number += 1
        unique = f"{stem} ({number}).pdf"
    taken.add(unique.casefold())
    return unique


def plain_reason(reason: str) -> str:
    """Why a PDF was left out, without the PDF library's own words, which can hold a path."""
    if reason.startswith("has no"):
        return (
            "it has no text to read. If it is a scan, run text recognition (OCR) on it first, "
            "then add it again."
        )
    if reason.startswith("cannot be read"):
        return "it cannot be opened. It may be damaged, or not a PDF."
    return f"{reason}."


def upload_collection(files: Sequence, settings: Settings, meter: UsageMeter) -> Collection:
    """The visitor's PDFs, indexed again only when they or the settings change."""
    state = st.session_state
    key = (tuple(f.file_id for f in files), settings.model_dump_json())
    if "uploads" in state and state.uploads[0] == key:
        return state.uploads[1]

    folder = upload_folder(str(UPLOADS), state.setdefault("visit", uuid4().hex))
    remove_folder(folder)  # a file that was taken off the list goes from the disk too
    folder.mkdir(parents=True, exist_ok=True)
    taken: set[str] = set()
    skipped, paths = {}, []
    for number, file in enumerate(files):
        name = safe_name(file.name, taken)
        if number >= MAX_FILES:
            skipped[name] = f"only {MAX_FILES} files can be searched at once."
        elif file.size > MAX_MB * 1024 * 1024:
            skipped[name] = f"it is larger than {MAX_MB} MB."
        else:
            (folder / name).write_bytes(file.getvalue())
            paths.append(folder / name)
    pipeline = None
    if paths:
        with st.spinner("Reading your PDFs."):
            try:
                pipeline, report = Pipeline.ingest(paths, settings, meter=meter)
                left_out = report.skipped
            except IngestError as error:
                left_out = error.skipped
        skipped |= {name: plain_reason(reason) for name, reason in left_out.items()}
    collection = Collection(pipeline, skipped=skipped)
    state.uploads = (key, collection)
    return collection


# --- Asking


def ask(asked: Asked, pipeline: Pipeline, settings: Settings, meter: UsageMeter) -> None:
    """Answer into `asked`. Nothing here may use Streamlit: see Asked."""
    try:
        llm = OpenAILLM(settings.llm, meter)
        asked.response = answer(asked.question, pipeline, llm)
        return
    except MissingKey:
        pass  # said beside the question already
    except CapReached:
        asked.problem = (
            "The token limit is reached, so no answer was written. The count is in "
            f"{shown(USAGE_FILE)}. To send more, raise max_input_tokens in {shown(LIMIT_FILE)}. "
            "Search still works: these passages are the closest to your question."
        )
    except MeterError:
        log.exception("the usage file cannot be used")
        asked.problem = (
            "The record of tokens used cannot be read or saved, so no paid question can be asked. "
            "Search still works: these passages are the closest to your question."
        )
    except RerankError as error:
        log.warning("the passages were not put in order: %s", error)
        asked.problem = (
            "No answer was written, because the model that puts the passages in order failed. Try "
            "again in a moment. If it keeps failing, check the key in OPENAI_API_KEY and the "
            "credit on its account. Search still works: these passages are the closest to your "
            "question."
        )
    except AnswerError as error:
        log.warning("no answer: %s", error)
        cause = error.__cause__
        if not isinstance(cause, LLMError):
            asked.problem = (
                "The answer is not shown, because its citations did not match the passages in two "
                "attempts. Try asking in other words."
            )
            return
        # Only the error's kind: the rest can repeat what was sent.
        asked.problem = (
            f"No answer was written: {cause.kind}. Try again in a moment. If it keeps failing, "
            f"check the key in {settings.llm.api_key_env} and the credit on its account. Search "
            "still works: these passages are the closest to your question."
        )
    asked.passages = closest(asked.question, pipeline)


def closest(question: str, pipeline: Pipeline) -> list[Chunk]:
    """The passages to show without an answer. No paid model orders them: it may be what failed."""
    if has_hosted_reranker(pipeline.settings):
        found = pipeline.retriever.retrieve(question, pipeline.settings.top_k)
    else:
        found = pipeline.retrieve(question)
    return [r.chunk for r in found]


def ask_or_explain(asked: Asked, pipeline: Pipeline, settings: Settings, meter: UsageMeter) -> None:
    try:
        ask(asked, pipeline, settings, meter)
    except Exception:
        log.exception("the question failed")
        asked.problem = "Something went wrong with this question. The terminal window says what."
    finally:
        asked.done.set()


def waiting() -> Asked | None:
    """The question that has no outcome yet, if there is one."""
    asked = st.session_state.get("asked")
    return asked if asked and not asked.done.is_set() else None


def is_running() -> bool:
    asked = waiting()
    return asked is not None and asked.claim.locked()


def submitted() -> None:
    question = st.session_state.question.strip()
    if (asked := waiting()) and not withdraw():  # it is being answered
        if question not in ("", asked.question):  # and not a double click, which says the same
            st.session_state.notice = STILL_BUSY
        return
    st.session_state.pop("asked", None)
    st.session_state.pop("notice", None)  # about the question that this one replaces
    if question:
        st.session_state.asked = Asked(question)
        st.session_state.may_send = True  # for the run that this click starts, and no other
    else:
        st.session_state.notice = "Type a question first."


def withdraw() -> bool:
    """Drop a question that has not been sent. Taking the claim keeps any other run from it."""
    asked = waiting()
    if asked is None or not asked.claim.acquire(blocking=False):
        return False
    asked.done.set()
    del st.session_state.asked
    return True


def forget_answer() -> None:
    if withdraw():
        st.session_state.notice = NOT_SENT
    st.session_state.pop("asked", None)


# --- The page


def note(text: str) -> None:
    """Small print. Not st.caption, which is too faint to read easily, for what a reader must know."""
    st.markdown(f":small[{text}]")


def sidebar(defaults: Settings) -> Settings:
    """The reader's settings, starting from the defaults."""
    with st.sidebar:
        st.header("Search settings")
        note("You can leave these as they are. They change which passages are found.")
        chunker = st.selectbox(
            "How the text is cut into passages",
            list(CHUNKERS),
            index=list(CHUNKERS).index(defaults.chunker.kind),
            format_func=CHUNKERS.get,
            help="A change builds the search index again, which can take several minutes.",
        )
        retriever = st.selectbox(
            "How to search",
            list(RETRIEVERS),
            index=list(RETRIEVERS).index(defaults.retriever.kind),
            format_func=RETRIEVERS.get,
            help="Meaning finds passages that say it in other words. Matching words suits exact "
            "names, such as IfcWall.",
        )
        models = list(dict.fromkeys([defaults.embedder.model, *EMBEDDERS]))
        model = st.selectbox(
            "Model that compares meaning",
            models,
            format_func=lambda name: EMBEDDERS.get(name, name),
            disabled=retriever == "bm25",
            help="It runs on this computer. Matching words does not use it. A change builds the "
            "search index again.",
        )
        most = max(MOST_PASSAGES, defaults.top_k)
        if defaults.reranker.model:
            most = min(most, defaults.reranker.pool)
        top_k = st.slider(
            "Passages to read",
            1,
            max(most, 2),  # a slider needs two ends
            defaults.top_k,
            help="How many passages the answer is written from. More passages use more tokens.",
        )
    chosen = defaults.changed(
        chunker={"kind": chunker}, retriever={"kind": retriever}, embedder={"model": model}
    )
    return Settings.model_validate(chosen.model_dump() | {"top_k": top_k})


def receiver(settings: Settings) -> str | None:
    """Who gets the text of a question, if it leaves this computer and its network."""
    if settings.llm.base_url is None:
        return "OpenAI"
    return "the answer model's server" if is_hosted(settings.llm.base_url) else None


def cost_note(settings: Settings, has_key: bool, meter: UsageMeter) -> None:
    if not has_key:
        st.warning(
            "No answers can be written, because no API key is set. Search still works and is "
            f"free. To get answers, set {settings.llm.api_key_env} and start the page again."
        )
        return
    ranks = has_llm_reranker(settings)
    to = [name for name in (receiver(settings), "OpenAI" if ranks else None) if name]
    if not to:
        note("Answers are written by a model on this computer or its network, at no charge.")
        return
    try:
        used = f"{meter.input_tokens:,} of {meter.max_input_tokens:,}"
    except MeterError:
        log.exception("the usage file cannot be used")
        st.warning(
            "The record of tokens used cannot be read, so no paid question can be asked. Search "
            "still works. The terminal window says more."
        )
        return
    note(
        f"Each question is {'two paid calls' if len(to) == 2 else 'a paid call'} to "
        f"{' and '.join(dict.fromkeys(to))}, or up to {4 * len(to)} if a reply cannot be used. "
        f"Tokens sent so far: {used}, a limit that is set in {shown(LIMIT_FILE)}. A token is a short "
        "piece of text, and the price is per token."
    )


def show_passage(chunk: Chunk, number: int, titles: dict[str, str], book: Book | None) -> None:
    source, page = chunk.metadata["source"], chunk.metadata["page_number"]
    st.text(f"[{number}] {titles.get(source, source)}, page {page}")
    with st.expander(f"Read passage {number}"):
        st.text(_WRAPPED.sub(r"\1 ", chunk.content))
        if book:
            st.text(f"File: {source}, page {page}")
            if address := book.chapters.get(source):
                st.markdown(f"[Open this chapter in the online book]({book.url}{address})")
            else:
                st.markdown(f"[Open the online book]({book.url})")


def show(asked: Asked, collection: Collection, book: Book | None, not_covered: str) -> None:
    response = asked.response
    st.text(f"You asked: {asked.question}")
    if asked.problem:
        st.error(asked.problem)
    if response and not response.covered:
        st.info(f"{not_covered}, going by the passages that were found.")
        st.text(response.answer)
    elif response:
        st.subheader("Answer")
        st.text(response.answer)
        st.subheader("Sources")
        _page_note(book)
        for citation in response.citations:
            chunk = response.chunks_used[citation.number - 1]
            show_passage(chunk, citation.number, collection.titles, book)
    elif asked.passages:
        st.subheader("Passages found")
        _page_note(book)
        for number, chunk in enumerate(asked.passages, 1):
            show_passage(chunk, number, collection.titles, book)


def _page_note(book: Book | None) -> None:
    if book:
        note("Pages are counted within each chapter's PDF.")


def show_skipped(skipped: dict[str, str]) -> None:
    if skipped:
        st.warning("Some files were left out:")
        for name, reason in skipped.items():
            st.text(f"{Path(name).name}: {reason}")


def about(book: Book, edition: str | None) -> None:
    st.divider()
    note(
        f"The book is [{book.title}]({book.url}), {f'edition {edition}' if edition else 'edition not stated'}, "
        f"by {book.author}. Its text is licensed [{book.licence}]({book.licence_url}) and its code "
        f"samples {book.code_licence}. Passages are shown as plain text, without the book's images."
    )


def page(may_send: bool) -> None:
    if not may_send and withdraw():
        st.session_state.notice = NOT_SENT
    defaults, meter = default_settings(), usage_meter()
    unranked = lacks_ranking_key(defaults)
    if unranked:
        defaults = defaults.changed(reranker={"model": None})
    listed = Book(**yaml.safe_load(BOOK.read_text(encoding="utf-8")))
    folder = PAPERS if any(PAPERS.glob("*.pdf")) else SAMPLE
    edition = edition_of(folder)
    if edition != listed.edition:
        listed.chapters.clear()  # they may have moved

    st.title("Ask the Bonsai book")
    st.write(
        "Ask about Bonsai, the building-model add-on for Blender. Each answer names its sources."
    )
    settings = sidebar(defaults)
    has_key = bool(os.environ.get(settings.llm.api_key_env))
    # `top_k` is applied to a copy below, so that a change of it opens nothing again.
    opened_with = Settings.model_validate(settings.model_dump() | {"top_k": defaults.top_k})

    where = st.radio(
        "Search in",
        ["book", "uploads"],
        format_func={"book": "The book", "uploads": "My PDFs"}.get,
        horizontal=True,
        on_change=forget_answer,
    )
    files = []
    if where == "uploads":
        files = st.file_uploader(
            f"Add PDFs, up to {MAX_FILES} files of {MAX_MB} MB each",
            type="pdf",
            accept_multiple_files=True,
            max_upload_size=MAX_MB,
            on_change=forget_answer,
        )
        kept = (
            "Your files are kept on the computer that runs this page until your visit ends, and "
            "are never searched together with the book."
        )
        if to := receiver(settings):
            kept += f" When you ask, passages from them are sent to {to} to write the answer."
        if has_llm_reranker(settings):
            kept += " Passages are also sent to OpenAI to put the best ones first."
        note(kept)
    elif folder == SAMPLE and (count := len(list(SAMPLE.glob("*.pdf")))):
        st.info(f"This copy holds {count} sample chapters, not the whole book.")

    # Opening an index can take minutes, and be stopped. Ask stays on until that is behind, because
    # a stopped page is not drawn again and would keep a button that is off.
    opens = (where, tuple(f.file_id for f in files), opened_with.model_dump_json())
    ready = st.session_state.get("opened") == opens
    with st.form("ask", border=False):
        st.text_input(
            "Your question",
            key="question",
            max_chars=MAX_QUESTION,
            placeholder="How do I cut an opening for a door?" if where == "book" else None,
        )
        st.form_submit_button(
            "Ask" if has_key else "Search",
            type="primary",
            on_click=submitted,
            disabled=is_running() or (ready and waiting() is not None),
        )
    cost_note(settings, has_key, meter)
    if unranked and has_key:  # without any key, the note above says what to set
        st.warning(
            "The passages are not put in order by a GPT model, because OPENAI_API_KEY is not set. "
            "The ones found may be less fitting."
        )

    if where == "book":
        collection = _open_the_book(folder, opened_with, meter)
    else:
        collection = upload_collection(files, opened_with, meter)
    st.session_state.opened = opens
    if not ready and waiting() and not is_running():
        st.session_state.may_send = True
        st.rerun()  # turns Ask off, then sends
    show_skipped(collection.skipped)

    subject = "Your PDFs do" if where == "uploads" else "The book does"
    if where == "book" and folder == SAMPLE:
        subject = "The sample chapters do"
    # One place that is emptied at once, so that the last answer is not seen under a new question.
    with st.empty().container():
        result(collection, settings, meter, listed if where == "book" else None, subject)
    about(listed, edition)


def result(
    collection: Collection, settings: Settings, meter: UsageMeter, book: Book | None, subject: str
) -> None:
    """Answer the question that is waiting, if there is one, and show what came of the last."""
    asked = st.session_state.get("asked")
    if asked and collection.pipeline is None:
        forget_answer()
        st.session_state.notice = "Add a PDF with text in it first."
        st.rerun()  # brings the button back, which was drawn as off for the question
    if asked and not asked.done.is_set():
        pipeline = copy.copy(collection.pipeline)  # the original is shared between visitors
        pipeline.settings = settings
        with st.spinner("Working on your question."):
            if asked.claim.acquire(blocking=False):
                ask_or_explain(asked, pipeline, settings, meter)
            else:
                asked.done.wait()
        st.rerun()  # brings the button back, and the new count of tokens

    show_notice()
    if asked:
        show(asked, collection, book, f"{subject} not cover this")


def show_notice() -> None:
    if notice := st.session_state.pop("notice", None):
        st.warning(notice)


def _open_the_book(folder: Path, settings: Settings, meter: UsageMeter) -> Collection:
    if not any(folder.glob("*.pdf")):
        raise Unusable("There are no PDFs of the book in data/papers or data/sample.")
    try:
        return book_collection(folder, settings, meter)
    except Exception as error:
        log.exception("the book's index could not be opened or built")
        raise Unusable(
            "The search index could not be prepared with these settings. Choose others in the "
            "sidebar, or look in the terminal window for the reason."
        ) from error


def main() -> None:
    may_send = st.session_state.pop("may_send", False)
    st.set_page_config(page_title="Ask the Bonsai book", layout="centered")
    try:
        page(may_send)
        return
    except Unusable as error:
        problem = str(error)
    except Exception:
        log.exception("the page failed")
        problem = "Something went wrong. Load the page again. The terminal window says what failed."
    if withdraw():
        st.session_state.notice = NOT_SENT
        if st.session_state.pop("opened", None):
            st.rerun()  # Ask may have been drawn as off
    st.error(problem)
    show_notice()


if __name__ == "__main__":
    main()
