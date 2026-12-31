"""The web page, run without a browser on invented PDFs, a stand-in embedder and a fake model."""

import importlib.util
import json
import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from mp4 import chunking, llm, pipeline
from mp4.answer import DraftAnswer
from mp4.llm import CapReached, FakeLLM, LLMError, MeterError

ROOT = Path(__file__).parents[1]
WALLS = "018-walls.pdf"
DOORS = "019-doors.pdf"
BOOK = {WALLS: "A wall type holds a material layer set.", DOORS: "A door fills an opening."}
QUESTION = "what does a wall type hold"
KEY = "sk-invented-key"


def pdf(text: str | None, title: str = "") -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        doc.set_metadata({"title": title})
        return doc.tobytes()


def covered(text: str = "It holds a material layer set [1].") -> DraftAnswer:
    return DraftAnswer(answer=text, covered=True)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(chunking, "count_tokens", lambda text: len(text.split()))
    monkeypatch.setenv("OPENAI_API_KEY", KEY)


@pytest.fixture
def root(tmp_path) -> Path:
    """A copy of the project that holds only what the page reads, with an invented book."""
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    shutil.copy(ROOT / "app.py", root)
    shutil.copy(ROOT / "config" / "usage.yaml", root / "config")
    baseline = yaml.safe_load((ROOT / "config" / "baseline.yaml").read_text(encoding="utf-8"))
    baseline["embedder"]["model"] = "hash-bow-64"
    (root / "config" / "baseline.yaml").write_text(yaml.safe_dump(baseline), encoding="utf-8")
    book = yaml.safe_load((ROOT / "config" / "book.yaml").read_text(encoding="utf-8"))
    book |= {
        "url": "https://book.example/",
        "edition": "v9.8.7",
        "chapters": {WALLS: "part-3/018/", DOORS: "part-3/019/"},
    }
    (root / "config" / "book.yaml").write_text(yaml.safe_dump(book), encoding="utf-8")
    papers = root / "data" / "papers"
    papers.mkdir(parents=True)
    for (name, text), title in zip(BOOK.items(), ["18. Walls", "19. Doors"], strict=True):
        (papers / name).write_bytes(pdf(text, title))
    (papers / "NOTICE.md").write_text("Made from a book, version v9.8.7.", encoding="utf-8")
    return root


@pytest.fixture
def model(monkeypatch) -> FakeLLM:
    """The answer model; a test puts its replies in `_replies`."""
    fake = FakeLLM([])
    monkeypatch.setattr(llm, "OpenAILLM", lambda settings, meter: fake)
    return fake


@pytest.fixture
def ingested(monkeypatch) -> list[list[str]]:
    """The file names of each index that was built."""
    built = []
    real = pipeline.Pipeline.ingest.__func__

    def ingest(cls, paths, *args, **kwargs):
        paths = list(paths)
        built.append([p.name for p in paths])
        return real(cls, paths, *args, **kwargs)

    monkeypatch.setattr(pipeline.Pipeline, "ingest", classmethod(ingest))
    return built


def limit(root: Path, tokens: object) -> None:
    text = yaml.safe_dump({"max_input_tokens": tokens})
    (root / "config" / "usage.yaml").write_text(text, encoding="utf-8")


def used(root: Path, tokens: int, folder: str = "local") -> None:
    (root / folder).mkdir(exist_ok=True)
    usage = {"input_tokens": tokens, "output_tokens": 6, "calls": []}
    (root / folder / "usage.json").write_text(json.dumps(usage), encoding="utf-8")


def open_page(root: Path) -> AppTest:
    page = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    assert not page.exception
    return page


def ask(page: AppTest, question: str = QUESTION) -> AppTest:
    page.text_input[0].set_value(question)
    page.button[0].click().run()
    assert not page.exception
    return page


def words(page: AppTest) -> str:
    """Everything the page says, wherever it stands."""
    kinds = ("title", "header", "subheader", "markdown", "caption", "text")
    alerts = ("info", "warning", "error", "success")
    said = [str(e.value) for kind in kinds + alerts for e in getattr(page, kind)]
    return "\n".join(said + [e.label for e in page.expander])


def plain(page: AppTest) -> str:
    return "\n".join(t.value for t in page.text)


def choice(page: AppTest, label: str):
    boxes = [*page.sidebar.selectbox, *page.sidebar.slider]
    return next(b for b in boxes if b.label == label)


def upload(page: AppTest, *files: tuple[str, bytes]) -> AppTest:
    page.radio[0].set_value("uploads").run()
    page.file_uploader[0].set_value([(name, data, "application/pdf") for name, data in files])
    page.run()
    assert not page.exception
    return page


# --- Settings


def test_the_sidebar_offers_each_setting_and_starts_from_the_baseline(root, model):
    page = open_page(root)
    assert choice(page, "How the text is cut into passages").value == "fixed"
    assert choice(page, "How to search").value == "dense"
    assert choice(page, "Model that compares meaning").value == "hash-bow-64"
    assert choice(page, "Passages to read").value == 10


def final(root: Path, **vary) -> None:
    grid = {"base": "baseline.yaml", "vary": vary}
    (root / "config" / "final.yaml").write_text(yaml.safe_dump(grid), encoding="utf-8")


def test_the_final_setup_gives_the_defaults_when_it_is_there(root, model):
    final(root, **{"chunker.kind": ["recursive"], "retriever.kind": ["hybrid"]})
    page = open_page(root)
    assert choice(page, "How the text is cut into passages").value == "recursive"
    assert choice(page, "How to search").value == "hybrid"
    assert choice(page, "Passages to read").value == 10  # as in its base file


def test_a_final_file_with_several_setups_is_refused_and_not_ignored(root, model):
    final(root, **{"retriever.kind": ["bm25", "hybrid"]})
    page = open_page(root)
    assert "config/final.yaml" in page.error[0].value and "one setup" in page.error[0].value
    assert not page.button


def test_a_broken_settings_file_is_named_without_a_traceback(root, model):
    (root / "config" / "baseline.yaml").write_text("chunker: {kind: other}", encoding="utf-8")
    page = open_page(root)
    assert "config/baseline.yaml" in page.error[0].value
    assert str(root) not in words(page)


# --- A GPT model that puts the passages in order


@pytest.fixture
def ranking(root, monkeypatch) -> FakeLLM:
    """The model of the final setup's reranker; a test puts its replies in `_replies`."""
    final(root, **{"reranker.model": ["gpt-5.4-mini"], "reranker.pool": [30]})
    fake = FakeLLM([])

    def build(settings, meter):
        fake.meter = meter
        return fake

    monkeypatch.setattr("mp4.registry.OpenAILLM", build)
    return fake


def test_a_gpt_model_orders_the_passages_and_its_calls_are_counted(root, model, ranking):
    ranking._replies.append({"order": [2]})
    model._replies.append(covered("A door fills it [1]."))
    page = open_page(root)
    said = words(page)
    assert "two paid calls to OpenAI, or up to 8" in said
    ask(page)
    assert BOOK[DOORS] in plain(page) and not page.error
    assert ranking.meter.path == root / "local" / "usage.json"
    assert not (root / "cache" / "rerank").exists()
    page.radio[0].set_value("uploads").run()
    assert "to put the best ones first" in words(page)


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (LLMError(f"away: {KEY}", "away"), "in order failed"),
        (CapReached("cap"), "token limit"),
        (MeterError("broken"), "tokens used"),
    ],
)
def test_a_ranking_that_fails_is_explained_and_the_search_still_shown(
    root, model, ranking, error, said
):
    ranking._replies.append(error)
    page = ask(open_page(root))
    assert said in page.error[0].value and KEY not in words(page)
    assert "Passages found" in [s.value for s in page.subheader] and BOOK[WALLS] in plain(page)
    assert len(ranking.calls) == 1 and model.calls == []


def test_an_answer_that_fails_does_not_pay_for_the_ranking_again(root, model, ranking):
    ranking._replies.append({"order": [1]})
    model._replies += broken_citation()
    page = ask(open_page(root))
    assert "citations" in page.error[0].value and len(ranking.calls) == 1


def test_without_a_key_search_works_without_the_ranking(root, monkeypatch, ranking):
    monkeypatch.delenv("OPENAI_API_KEY")
    page = open_page(root)
    assert "free" in page.warning[0].value and len(page.warning) == 1
    ask(page)
    assert BOOK[WALLS] in plain(page) and not page.error and ranking.calls == []


def test_a_model_on_this_computer_answers_without_the_ranking_and_says_so(
    root, model, monkeypatch, ranking
):
    server = {"llm.model": ["local"], "llm.base_url": ["http://127.0.0.1:8080/v1"],
              "llm.api_key_env": ["LOCAL_LLM_API_KEY"]}  # fmt: skip
    final(root, **{"reranker.model": ["gpt-5.4-mini"], **server})
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "invented")
    assert "a paid call to OpenAI, or up to 4" in words(open_page(root))
    monkeypatch.delenv("OPENAI_API_KEY")
    model._replies.append(covered())
    page = ask(open_page(root))
    assert "OPENAI_API_KEY is not set" in page.warning[0].value
    assert "layer set [1]" in plain(page) and "at no charge" in words(page)


def test_passages_to_read_stays_within_the_rerankers_pool(root, model):
    final(root, **{"reranker.model": ["hash-rerank-x"], "reranker.pool": [12]})
    assert choice(open_page(root), "Passages to read").max == 12


def test_the_number_of_passages_is_what_the_model_reads(root, model, ingested):
    page = open_page(root)
    choice(page, "Passages to read").set_value(1).run()
    model._replies.append(covered())
    ask(page)
    assert model.calls[0][0].count("<passage ") == 1
    assert len(ingested) == 1


def test_a_change_of_chunker_or_model_builds_another_index(root, model, ingested):
    page = open_page(root)
    choice(page, "How the text is cut into passages").set_value("recursive").run()
    assert len(ingested) == 2
    page.run()
    choice(page, "How the text is cut into passages").set_value("fixed").run()
    assert len(ingested) == 2  # the first one is still there


def test_a_saved_index_is_opened_again_and_a_changed_book_is_not_served_from_it(
    root, model, ingested
):
    import streamlit as st

    open_page(root)
    st.cache_resource.clear()  # as when the page is started again
    open_page(root)
    assert len(ingested) == 1
    (root / "data" / "papers" / DOORS).write_bytes(pdf("Doors have changed.", "19. Doors"))
    open_page(root)
    assert len(ingested) == 2


@pytest.mark.parametrize("emptied", ["chunks.jsonl", "vectors.npy"])
def test_a_damaged_index_is_built_again(root, model, ingested, emptied):
    import streamlit as st

    open_page(root)
    [file] = (root / "cache" / "indices").glob(f"*/{emptied}")
    file.write_bytes(b"")
    st.cache_resource.clear()
    open_page(root)
    assert len(ingested) == 2


def test_a_chapter_left_out_of_the_index_is_named_without_a_path_and_again_later(
    root, model, monkeypatch
):
    import streamlit as st

    locked = root / "data" / "papers" / "020-roofs.pdf"
    locked.write_bytes(pdf("A roof covers a building."))
    real = Path.read_bytes

    def read_bytes(path):
        if path == locked:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    page = open_page(root)
    assert "020-roofs.pdf: it cannot be opened" in plain(page)
    assert str(root) not in words(page)
    st.cache_resource.clear()  # as when the page is started again
    page = open_page(root)
    assert "020-roofs.pdf: it was left out" in plain(page)
    assert WALLS not in plain(page)


def test_the_page_says_when_it_builds_an_index_and_when_it_only_opens_one(root, model, monkeypatch):
    import streamlit as st

    said = []
    real = st.spinner

    def spinner(text, **kwargs):
        said.append(text.split()[0])
        return real(text, **kwargs)

    monkeypatch.setattr(st, "spinner", spinner)
    page = open_page(root)
    page.run()
    choice(page, "How to search").set_value("hybrid").run()
    assert said == ["Building", "Opening", "Opening"]
    # An index made for word search alone has no vectors, so searching by meaning builds it again.
    choice(page, "How the text is cut into passages").set_value("recursive")
    choice(page, "How to search").set_value("bm25").run()
    choice(page, "How to search").set_value("hybrid").run()
    assert said[3:] == ["Building", "Building"]


def test_a_sentence_runs_on_over_the_pdfs_line_breaks_and_a_list_or_code_does_not(root, model):
    prose = "Set the thickness on the wall type, because every wall that has the type"
    shown = f"{prose} follows it.\n1. Open the panel.\nwall = model.by_type('IfcWall')\nprint(wall)"
    (root / "data" / "papers" / WALLS).write_bytes(
        pdf(shown.replace("type follows", "type\nfollows"))
    )
    model._replies.append(covered())
    page = ask(open_page(root), "thickness wall type")
    assert shown in [t.value for t in page.expander[0].text]


def test_word_search_can_be_followed_by_search_by_meaning(root, model):
    page = open_page(root)
    choice(page, "How to search").set_value("bm25").run()
    assert choice(page, "Model that compares meaning").disabled
    choice(page, "How to search").set_value("hybrid").run()
    assert not page.exception and not page.error


# --- Answers


def test_an_answer_comes_with_its_sources_and_their_passages(root, model):
    model._replies.append(covered())
    page = ask(open_page(root))
    said = plain(page)
    assert f"You asked: {QUESTION}" in said
    assert "It holds a material layer set [1]." in said
    assert "[1] 18. Walls, page 1" in said
    assert [e.label for e in page.expander] == ["Read passage 1"]
    inside = page.expander[0]
    assert BOOK[WALLS] in "\n".join(t.value for t in inside.text)
    assert WALLS in "\n".join(t.value for t in inside.text)
    assert "https://book.example/part-3/018/" in "\n".join(m.value for m in page.markdown)


def test_only_cited_passages_are_sources(root, model):
    model._replies.append(covered("A door fills an opening [2]."))
    page = ask(open_page(root))
    assert [e.label for e in page.expander] == ["Read passage 2"]
    assert "[2] 19. Doors, page 1" in plain(page)


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_question_asks_for_one(root, model, blank):
    page = ask(open_page(root), blank)
    assert [w.value for w in page.warning] == ["Type a question first."]
    assert not model.calls


def test_a_question_that_the_book_does_not_answer_shows_no_sources(root, model):
    model._replies.append(DraftAnswer(answer="Nothing on lifts.", covered=False))
    page = ask(open_page(root), "how do lifts work")
    assert "The book does not cover this" in page.info[0].value
    assert "Nothing on lifts." in plain(page)
    assert not page.expander
    assert "Sources" not in [s.value for s in page.subheader]


def test_an_answer_is_not_asked_for_again_when_something_else_changes(root, model):
    model._replies.append(covered())
    page = ask(open_page(root))
    choice(page, "Passages to read").set_value(3).run()
    page.run()
    assert len(model.calls) == 1
    assert "It holds a material layer set [1]." in plain(page)


def test_a_second_question_replaces_the_first_whole(root, model):
    model._replies += [covered(), covered("A door fills an opening [1].")]
    page = ask(ask(open_page(root)), "what fills an opening")
    said = plain(page)
    assert "You asked: what fills an opening" in said and "19. Doors" in said
    assert QUESTION not in said and "layer set [1]" not in said


def test_a_blank_question_does_not_leave_the_last_answer_under_it(root, model):
    model._replies.append(covered())
    page = ask(ask(open_page(root)), " ")
    assert "You asked" not in plain(page)


def test_two_visitors_do_not_see_each_others_answers(root, model):
    model._replies.append(covered())
    one, two = open_page(root), open_page(root)
    ask(one)
    two.run()
    assert "You asked" in plain(one) and "You asked" not in plain(two)


def the_page(root: Path):
    """The page's code, without running it."""
    spec = importlib.util.spec_from_file_location("the_page", root / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # where dataclasses look up their own module
    spec.loader.exec_module(module)
    return module


def unfinished(root: Path):
    """A question that another run of the page has claimed and is still working on."""
    asked = the_page(root).Asked("an earlier question")
    asked.claim.acquire()
    return asked


def test_a_run_that_replaces_another_waits_for_its_answer_and_does_not_pay_again(root, model):
    page = open_page(root)
    asked = page.session_state["asked"] = unfinished(root)

    def finish():
        asked.problem = "What came of the earlier question."
        asked.done.set()

    timer = threading.Timer(0.5, finish)
    timer.start()
    page.run()
    timer.join()
    assert "You asked: an earlier question" in plain(page)
    assert page.error[0].value == "What came of the earlier question."
    assert not model.calls and not page.button[0].disabled


def test_a_question_sent_while_one_is_running_is_not_charged(root, model):
    page = open_page(root)
    asked = page.session_state["asked"] = unfinished(root)
    timer = threading.Timer(0.5, asked.done.set)
    timer.start()
    ask(page, "a second question")
    timer.join()
    assert "You asked: an earlier question" in plain(page)
    assert not model.calls
    assert "new question was not sent" in page.warning[0].value
    assert page.text_input[0].value == "a second question" and not page.button[0].disabled


def test_a_double_click_is_not_charged_twice_and_says_nothing(root, model):
    page = open_page(root)
    asked = page.session_state["asked"] = unfinished(root)
    timer = threading.Timer(0.5, asked.done.set)
    timer.start()
    ask(page, " an earlier question ")
    timer.join()
    assert not model.calls and not page.warning


def test_a_question_that_is_sent_at_the_moment_of_a_second_click_is_not_replaced(root, model):
    page = open_page(root)
    asked = page.session_state["asked"] = unfinished(root)
    # Not claimed when the click is looked at, and claimed by the first run just before it is taken.
    asked.claim = SimpleNamespace(locked=lambda: False, acquire=lambda blocking: False)
    timer = threading.Timer(0.5, asked.done.set)
    timer.start()
    ask(page, "a second question")
    timer.join()
    assert page.session_state["asked"] is asked and not model.calls


def test_answering_uses_nothing_of_streamlit(root, model):
    module = the_page(root)
    module.st = None  # another thread may have stopped the run, which ends at its next use
    settings = module.default_settings()
    book = pipeline.Pipeline.ingest(sorted((root / "data" / "papers").glob("*.pdf")), settings)[0]
    model._replies.append(covered())
    asked = module.Asked(QUESTION)
    module.ask(asked, book, settings, llm.UsageMeter(root / "count.json"))
    assert asked.response.covered and asked.problem is None


def broken_chunker(monkeypatch, kind: str) -> None:
    """No index can be built with this way of cutting."""
    real = pipeline.build_chunker

    def build_chunker(settings, embedder):
        if settings.chunker.kind == kind:
            raise RuntimeError("no such model")
        return real(settings, embedder)

    monkeypatch.setattr(pipeline, "build_chunker", build_chunker)


def test_a_question_that_met_a_failed_index_is_not_sent_by_a_changed_setting(
    root, model, monkeypatch
):
    broken_chunker(monkeypatch, "fixed")
    page = ask(open_page(root))
    assert "could not be prepared" in page.error[0].value
    assert "was not sent" in page.warning[0].value
    assert page.text_input[0].value == QUESTION and not page.button[0].disabled
    choice(page, "How the text is cut into passages").set_value("recursive").run()
    assert not page.error and not model.calls
    assert not page.button[0].disabled and page.text_input[0].value == QUESTION
    model._replies.append(covered())
    page.button[0].click().run()
    assert len(model.calls) == 1 and "layer set [1]" in plain(page)


def test_a_question_is_not_sent_later_when_its_index_fails_after_it_once_opened(
    root, model, monkeypatch
):
    page = open_page(root)
    shutil.rmtree(root / "data")
    ask(page)
    assert "was not sent" in page.warning[0].value and not page.button[0].disabled
    assert not model.calls


def test_a_question_stopped_while_the_index_opens_is_not_sent_by_a_changed_setting(
    root, model, monkeypatch
):
    import streamlit as st

    page = open_page(root)
    real = st.spinner
    disabled = []

    def stopped(text, **kwargs):
        if "index" in text:
            st.stop()  # what the page's Stop button does at the next use of Streamlit
        return real(text, **kwargs)

    choice(page, "How the text is cut into passages").set_value("recursive")
    with monkeypatch.context() as patch:
        patch.setattr(st, "spinner", stopped)
        ask(page)
        disabled.append(page.button[0].disabled)
    choice(page, "Passages to read").set_value(3).run()
    disabled.append(page.button[0].disabled)
    assert not model.calls and disabled == [False, False]
    assert "was not sent" in page.warning[0].value
    assert page.text_input[0].value == QUESTION
    page.run()
    assert not page.warning  # said once
    model._replies.append(covered())
    page.button[0].click().run()
    assert len(model.calls) == 1


def test_an_unsent_question_is_mentioned_when_the_place_to_search_changes(root, model, monkeypatch):
    import streamlit as st

    page = open_page(root)
    with monkeypatch.context() as patch:
        patch.setattr(st, "spinner", lambda *args, **kwargs: st.stop())
        ask(page)
    page.radio[0].set_value("uploads").run()
    assert "was not sent" in page.warning[0].value and not model.calls
    page.radio[0].set_value("book").run()
    model._replies.append(covered())
    page.button[0].click().run()
    assert not page.warning and len(model.calls) == 1


def test_ask_is_off_while_the_model_is_working(root, monkeypatch):
    seen = []

    class Watching(FakeLLM):
        def structured(self, *args, **kwargs):
            seen.append(drawn[-1])
            return super().structured(*args, **kwargs)

    import streamlit as st

    drawn = []
    real = st.form_submit_button

    def button(*args, **kwargs):
        drawn.append(kwargs["disabled"])
        return real(*args, **kwargs)

    monkeypatch.setattr(st, "form_submit_button", button)
    fake = Watching([covered(), covered()])
    monkeypatch.setattr(llm, "OpenAILLM", lambda settings, meter: fake)
    page = ask(open_page(root))
    choice(page, "How the text is cut into passages").set_value("recursive")
    ask(page)  # an index has to be built first
    assert seen == [True, True] and not page.button[0].disabled


def test_markup_in_an_answer_or_a_passage_is_only_ever_plain_text(root, model):
    bad = "<b>bold</b> [link](https://bad.example) ![x](https://bad.example/x.png)"
    (root / "data" / "papers" / WALLS).write_bytes(pdf(f"A wall type. {bad}", f"18. {bad}"))
    model._replies.append(covered(f"{bad} [1]"))
    page = ask(open_page(root))
    assert plain(page).count(bad) == 3  # the answer, the chapter's name and the passage
    formatted = [m.value for m in page.markdown] + [c.value for c in page.caption]
    assert not any("bad.example" in f for f in formatted + [e.label for e in page.expander])
    assert not any(m.allow_html for m in page.markdown)


# --- What can go wrong


def broken_citation(count: int = 2) -> list[DraftAnswer]:
    return [covered("It holds a set [9].")] * count


def test_an_answer_with_citations_that_do_not_hold_is_an_error(root, model):
    model._replies += broken_citation()
    page = ask(open_page(root))
    assert "citations" in page.error[0].value
    assert "[9]" not in words(page) and not page.expander


@pytest.mark.parametrize(
    "kind",
    [
        "the model server refused the request (401)",
        "the model server refused the request (403)",
        "the model server refused the request (429)",
        "the model server refused the request (503)",
        "could not reach the model server at OpenAI",
    ],
)
def test_a_failed_call_says_what_kind_and_still_shows_the_passages(root, model, kind):
    model._replies.append(LLMError(f"{kind}: wrong key sk-inv*****key", kind))
    page = ask(open_page(root))
    assert kind in page.error[0].value
    assert "sk-" not in words(page)
    assert "Passages found" in [s.value for s in page.subheader]
    assert BOOK[WALLS] in plain(page)
    assert "Answer" not in [s.value for s in page.subheader]


@pytest.mark.parametrize(
    ("status", "code"), [(401, "invalid_api_key"), (429, "insufficient_quota")]
)
def test_a_refused_key_or_no_credit_leaves_search_working(root, monkeypatch, status, code):
    """With the real client, whose server is replaced."""

    def refuse(transport, request):
        body = {"error": {"message": f"{code} for {KEY}", "code": code}}
        return httpx.Response(status, json=body, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    page = ask(open_page(root))
    assert f"({status})" in page.error[0].value and KEY not in words(page)
    assert BOOK[WALLS] in plain(page)


def test_a_call_that_is_still_running_counts_against_the_cap_for_every_visitor(root, monkeypatch):
    meters = []

    class Metered(FakeLLM):
        def __init__(self, settings, meter):
            super().__init__([covered()])
            meters.append(meter)

        def structured(self, *args, **kwargs):
            with meters[-1].reserve(80):
                return super().structured(*args, **kwargs)

    monkeypatch.setattr(llm, "OpenAILLM", Metered)
    limit(root, 100)
    one, two = open_page(root), open_page(root)
    ask(one)
    assert "layer set [1]" in plain(one)
    with meters[0].reserve(80):  # another question of the first visitor's, not answered yet
        ask(two)
    assert "token limit" in two.error[0].value and BOOK[WALLS] in plain(two)


@pytest.mark.parametrize("error", [CapReached("cap in {}"), MeterError("file {} is broken")])
def test_a_question_that_cannot_be_paid_for_still_finds_passages(root, model, error):
    model._replies.append(type(error)(str(error).format(root)))
    page = ask(open_page(root))
    assert page.error and str(root) not in words(page)
    assert "Passages found" in [s.value for s in page.subheader]
    assert BOOK[WALLS] in plain(page)


def test_an_unexpected_failure_is_logged_and_not_shown(root, model, caplog):
    model._replies.append(RuntimeError(f"secret detail in {root}"))
    with caplog.at_level(logging.ERROR):
        page = ask(open_page(root))
    assert "went wrong" in page.error[0].value
    assert "secret detail" not in words(page) and "secret detail" in caplog.text


def test_without_a_key_search_still_works(root, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    page = open_page(root)
    assert "OPENAI_API_KEY" in page.warning[0].value
    assert page.button[0].label == "Search"
    ask(page)
    assert "Passages found" in [s.value for s in page.subheader]
    assert BOOK[WALLS] in plain(page)
    assert not page.error


def test_a_book_that_cannot_be_read_is_explained(root, model):
    for path in (root / "data" / "papers").glob("*.pdf"):
        path.write_bytes(pdf(None))
    page = open_page(root)
    assert "could not be prepared" in page.error[0].value
    assert str(root) not in words(page)


def test_no_book_at_all_is_explained(root, model):
    shutil.rmtree(root / "data")
    assert "no PDFs of the book" in open_page(root).error[0].value


# --- What the page says about cost, and about the book


def test_the_cost_and_the_tokens_used_are_shown(root, model):
    used(root, 12_345)
    used(root, 6_000_000, "results")  # what the evaluation sent, which is no concern of a reader's
    said = words(open_page(root))
    assert "paid" in said and "12,345 of 1,000,000" in said and "config/usage.yaml" in said


@pytest.mark.parametrize("ranked", [False, True])
def test_at_the_limit_the_page_says_how_to_raise_it_and_goes_on_once_it_is_raised(
    root, monkeypatch, ranked
):
    """With the real client, whose server is replaced."""
    sent = []

    def reply(transport, request):
        sent.append(request)
        ranking = "order" in json.dumps(json.loads(request.content)["response_format"])
        content = {"order": [1]} if ranking else covered().model_dump()
        message = {"role": "assistant", "content": json.dumps(content)}
        body = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 70, "completion_tokens": 8, "total_tokens": 78}}  # fmt: skip
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    if ranked:
        final(root, **{"reranker.model": ["gpt-5.4-mini"]})
    limit(root, 500)
    used(root, 499)
    page = ask(open_page(root))
    said = page.error[0].value
    assert "token limit" in said and "local/usage.json" in said
    assert "raise max_input_tokens in config/usage.yaml" in said and str(root) not in words(page)
    assert not sent and BOOK[WALLS] in plain(page)
    limit(root, 100_000)
    ask(page)  # without starting the page again
    assert "layer set [1]" in plain(page) and len(sent) == 1 + ranked
    assert f"{499 + 70 * len(sent)} of 100,000" in words(page)


def test_a_limit_that_cannot_be_read_is_named_without_a_traceback(root, model):
    limit(root, "many")
    page = open_page(root)
    assert "config/usage.yaml" in page.error[0].value and str(root) not in words(page)


def test_a_usage_file_that_cannot_be_read_is_explained_without_its_path(root, model):
    used(root, 0)
    (root / "local" / "usage.json").write_text("{", encoding="utf-8")
    page = open_page(root)
    assert "tokens used" in page.warning[0].value and str(root) not in words(page)


def test_a_model_on_this_computer_is_not_called_paid_or_openai(root, model, monkeypatch):
    path = root / "config" / "baseline.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["llm"] = {"model": "local", "base_url": "http://127.0.0.1:8080/v1"}
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "invented")
    page = open_page(root)
    page.radio[0].set_value("uploads").run()
    assert "paid" not in words(page) and "OpenAI" not in words(page)


def test_the_edition_and_licence_are_named(root, model):
    said = words(open_page(root))
    assert "edition v9.8.7" in said and "CC BY-NC-SA 4.0" in said


def test_another_edition_links_to_the_front_page(root, model):
    notice = root / "data" / "papers" / "NOTICE.md"
    notice.write_text("Made from a book, version v10.0.", encoding="utf-8")
    model._replies.append(covered())
    said = words(ask(open_page(root)))
    assert "edition v10.0" in said and "part-3/018" not in said
    assert "https://book.example/" in said


def test_sample_chapters_are_not_presented_as_the_whole_book(root, model):
    (root / "data" / "papers").rename(root / "data" / "sample")
    model._replies.append(DraftAnswer(answer="", covered=False))
    page = open_page(root)
    assert "2 sample chapters" in words(page)
    assert "The sample chapters do not cover this" in ask(page).info[-1].value


def test_the_committed_list_of_chapters_fits_the_committed_samples():
    book = yaml.safe_load((ROOT / "config" / "book.yaml").read_text(encoding="utf-8"))
    samples = [p.name for p in (ROOT / "data" / "sample").glob("*.pdf")]
    assert samples and set(samples) <= set(book["chapters"])
    assert f"version {book['edition']}" in (ROOT / "data" / "sample" / "NOTICE.md").read_text(
        encoding="utf-8"
    )


# --- Uploads


def test_an_upload_is_searched_alone(root, model):
    page = upload(open_page(root), ("notes.pdf", pdf("A wall type in my notes.")))
    model._replies.append(covered())
    ask(page)
    assert "my notes" in model.calls[0][0] and "layer set" not in model.calls[0][0]
    assert "[1] notes.pdf, page 1" in plain(page)
    assert "book.example/part" not in words(page)


def test_the_book_is_not_mixed_with_an_upload(root, model):
    page = upload(open_page(root), ("notes.pdf", pdf("A wall type in my notes.")))
    page.radio[0].set_value("book").run()
    model._replies.append(covered())
    ask(page)
    assert "my notes" not in model.calls[0][0] and BOOK[WALLS] in model.calls[0][0]


def test_an_upload_without_text_is_named_with_the_reason(root, model):
    page = upload(open_page(root), ("scan.pdf", pdf(None)), ("good.pdf", pdf("A wall type.")))
    assert "scan.pdf" in plain(page) and "no text" in plain(page)
    model._replies.append(covered())
    assert "[1] good.pdf, page 1" in plain(ask(page))


def test_with_only_unreadable_uploads_there_is_nothing_to_ask(root, model):
    page = upload(open_page(root), ("scan.pdf", pdf(None)), ("fake.pdf", b"not a PDF"))
    assert "scan.pdf" in plain(page) and "fake.pdf" in plain(page)
    ask(page)
    assert "Add a PDF" in page.warning[-1].value
    assert not model.calls and not page.button[0].disabled


def test_without_a_pdf_the_page_asks_for_one_and_can_be_asked_again(root, model):
    page = open_page(root)
    page.radio[0].set_value("uploads").run()
    for _ in range(2):
        ask(page)
        assert [w.value for w in page.warning] == ["Add a PDF with text in it first."]
        assert not page.button[0].disabled and page.text_input[0].value == QUESTION
    assert not model.calls


def test_a_file_over_the_size_limit_is_not_read(root, model, ingested):
    before = len(ingested)
    page = upload(open_page(root), ("big.pdf", b"%PDF" + bytes(20 * 1024 * 1024)))
    assert "big.pdf" in plain(page) and "20 MB" in plain(page)
    assert len(ingested) == before + 1  # the book only


def test_too_many_files_are_refused(root, model):
    files = [(f"{n}.pdf", pdf(f"Text {n}.")) for n in range(11)]
    page = upload(open_page(root), *files)
    assert "10.pdf" in plain(page) and "10 files" in plain(page)


def with_a_colon(*names: str):
    """A name that Streamlit itself refuses on Windows, before the page sees it."""
    return pytest.param(*names, marks=pytest.mark.skipif(os.name == "nt", reason="has a colon"))


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ("../../../evil.pdf", "evil.pdf"),
        ("..\\..\\evil.pdf", "evil.pdf"),
        with_a_colon("C:\\Users\\someone\\a.pdf", "a.pdf"),
        ("CON.pdf", "_CON.pdf"),
        ("<b>x</b>.pdf", "b_.pdf"),
        with_a_colon("a:b|c?.PDF", "a_b_c_.pdf"),
        ("...pdf", "file.pdf"),
        ("Grundriß Büro.pdf", "Grundriß Büro.pdf"),
        ("n" * 300 + ".pdf", "n" * 80 + ".pdf"),
        pytest.param("\U00020000" * 300 + ".pdf", "\U00020000" * 50 + ".pdf", id="4 bytes each"),
    ],
)
def test_file_names_are_made_safe(root, model, given, kept):
    page = upload(open_page(root), (given, pdf("A wall type.")))
    stored = [p.name for p in (root / "cache" / "uploads").rglob("*") if p.is_file()]
    assert stored == [kept]
    assert not page.error


def test_two_uploads_with_one_name_are_both_kept(root, model):
    upload(open_page(root), ("a.pdf", pdf("One.")), ("A.pdf", pdf("Two.")))
    stored = {p.name for p in (root / "cache" / "uploads").rglob("*") if p.is_file()}
    assert stored == {"a.pdf", "A (2).pdf"}


def test_each_visit_has_its_own_folder_and_a_removed_file_is_gone(root, model):
    one, two = open_page(root), open_page(root)
    upload(one, ("one.pdf", pdf("One.")))
    upload(two, ("two.pdf", pdf("Two.")))
    folders = list((root / "cache" / "uploads").iterdir())
    assert sorted([p.name for p in f.iterdir()] for f in folders) == [["one.pdf"], ["two.pdf"]]
    one.file_uploader[0].set_value([]).run()
    assert [p.name for p in (root / "cache" / "uploads").rglob("*.pdf")] == ["two.pdf"]


def test_the_page_says_where_uploaded_text_goes(root, model):
    page = open_page(root)
    page.radio[0].set_value("uploads").run()
    assert "sent to OpenAI" in words(page) and "20 MB" in page.file_uploader[0].label


def test_changing_where_to_search_puts_the_old_answer_away(root, model):
    model._replies.append(covered())
    page = ask(open_page(root))
    page.radio[0].set_value("uploads").run()
    assert "You asked" not in plain(page)
