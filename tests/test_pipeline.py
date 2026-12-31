import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pymupdf
import pytest
import yaml

from mp4 import chunking
from mp4.config import Settings, load_settings
from mp4.embedding import HashEmbedder
from mp4.pipeline import IndexMismatch, IngestError, Pipeline
from mp4.schemas import Chunk, stable_id

ROOT = Path(__file__).parents[1]
BASELINE = ROOT / "config" / "baseline.yaml"
RERANKER = "some-cross-encoder"

PAGES = {
    "walls.pdf": "A wall type holds a material layer set.",
    "openings.pdf": "Openings cut a void in a wall for a door or a window.",
    "grids.pdf": "Grids and levels set out the columns and beams.",
    "maps.pdf": "Georeferencing places the model on a map.",
}
QUERY = "how do I cut a door opening in a wall"


class LengthCrossEncoder:
    """Scores a passage by its length, which is unlike any first-stage order."""

    def __init__(self, model):
        self.calls: list[int] = []

    def predict(self, pairs, **kwargs):
        self.calls.append(len(pairs))
        return np.array([len(text) for _, text in pairs], dtype="float32")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(chunking, "count_tokens", lambda text: len(text.split()))
    models = types.ModuleType("sentence_transformers")
    models.CrossEncoder = LengthCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", models)


def settings(**sections) -> Settings:
    data = load_settings(BASELINE).model_dump()
    data["embedder"]["model"] = "hash-bow-64"
    for section, values in sections.items():
        if isinstance(values, dict):
            data[section] |= values
        else:
            data[section] = values
    return Settings.model_validate(data)


def write_pdf(path: Path, text: str | None) -> Path:
    with pymupdf.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        doc.save(path)
    return path


@pytest.fixture
def pdfs(tmp_path) -> list[Path]:
    folder = tmp_path / "pdfs"
    folder.mkdir()
    return [write_pdf(folder / name, text) for name, text in PAGES.items()]


def ingest(paths, **sections) -> Pipeline:
    return Pipeline.ingest(paths, settings(**sections))[0]


def seen(results) -> list[tuple]:
    return [(r.chunk.id, r.chunk.content, r.score, r.retriever_type) for r in results]


# --- ingest ---


def test_a_textless_pdf_is_reported_and_the_others_ingest(tmp_path, pdfs):
    scan = write_pdf(tmp_path / "scan.pdf", None)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    pipeline, report = Pipeline.ingest([scan, pdfs[0], broken], settings())
    assert report.ingested == ["walls.pdf"]
    assert "no extractable text" in report.skipped["scan.pdf"]
    assert "cannot be read" in report.skipped["broken.pdf"]
    assert report.chunks == 1 and report.seconds >= 0
    assert [r.chunk.metadata["source"] for r in pipeline.retrieve("wall")] == ["walls.pdf"]


def test_the_same_bytes_under_two_names_give_one_document(pdfs):
    copy = pdfs[0].with_name("copy.pdf")
    copy.write_bytes(pdfs[0].read_bytes())
    pipeline, report = Pipeline.ingest([pdfs[0], copy, pdfs[1]], settings())
    assert report.ingested == ["walls.pdf", "openings.pdf"]
    assert report.skipped == {"copy.pdf": "same content as walls.pdf"}
    assert report.chunks == 2 == len(pipeline.retrieve("wall", 10))


def test_files_that_share_a_name_are_each_reported(tmp_path, pdfs):
    scans = []
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        scans.append(write_pdf(tmp_path / folder / "scan.pdf", None))
    report = Pipeline.ingest([*scans, pdfs[0]], settings())[1]
    assert set(report.skipped) == {"scan.pdf", str(scans[1])}


@pytest.mark.parametrize("names", [[], ["scan.pdf"]])
def test_no_usable_pdf_raises_with_the_reasons(tmp_path, names):
    paths = [write_pdf(tmp_path / name, None) for name in names]
    with pytest.raises(IngestError, match="no PDF could be ingested") as error:
        Pipeline.ingest(paths, settings())
    assert list(error.value.skipped) == names


# --- save and load ---


@pytest.mark.parametrize("kind", ["dense", "bm25", "hybrid"])
def test_a_loaded_index_answers_as_the_built_one(tmp_path, pdfs, kind):
    built = ingest(pdfs, retriever={"kind": kind})
    built.save(tmp_path / "index")
    loaded = Pipeline.load(tmp_path / "index", settings(retriever={"kind": kind}))
    assert seen(loaded.retrieve(QUERY, 3)) == seen(built.retrieve(QUERY, 3))


def test_loading_embeds_only_the_question(tmp_path, pdfs, monkeypatch):
    ingest(pdfs).save(tmp_path / "index")
    embedded = []
    real = HashEmbedder.embed
    monkeypatch.setattr(
        HashEmbedder, "embed", lambda self, texts: embedded.extend(texts) or real(self, texts)
    )
    Pipeline.load(tmp_path / "index", settings()).retrieve(QUERY)
    assert embedded == [QUERY]


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"chunker": {"size": 100}}, ['"size": 200', '"size": 100']),
        ({"chunker": {"kind": "recursive"}}, ['"kind": "fixed"', '"kind": "recursive"']),
        ({"embedder": {"model": "hash-bow-32"}}, ["hash-bow-64", "hash-bow-32"]),
    ],
)
def test_loading_with_other_index_settings_names_both(tmp_path, pdfs, changed, named):
    ingest(pdfs).save(tmp_path / "index")
    with pytest.raises(IndexMismatch) as error:
        Pipeline.load(tmp_path / "index", settings(**changed))
    assert all(text in str(error.value) for text in named)


def test_search_settings_can_change_without_a_rebuild(tmp_path, pdfs):
    ingest(pdfs, retriever={"kind": "hybrid"}).save(tmp_path / "index")
    other = settings(retriever={"kind": "hybrid", "alpha": 0.7}, top_k=2)
    assert len(Pipeline.load(tmp_path / "index", other).retrieve(QUERY)) == 2


def test_another_format_version_is_refused(tmp_path, pdfs):
    ingest(pdfs).save(tmp_path / "index")
    manifest = tmp_path / "index" / "index.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps(data | {"format": 99}), encoding="utf-8")
    with pytest.raises(IndexMismatch, match="format 99"):
        Pipeline.load(tmp_path / "index", settings())


@pytest.mark.parametrize("kind", ["dense", "hybrid"])
def test_a_bm25_index_cannot_be_searched_by_vector(tmp_path, pdfs, kind):
    ingest(pdfs, retriever={"kind": "bm25"}).save(tmp_path / "index")
    assert not (tmp_path / "index" / "vectors.npy").exists()
    with pytest.raises(IndexMismatch, match=f"no vectors.*{kind}"):
        Pipeline.load(tmp_path / "index", settings(retriever={"kind": kind}))


def test_saving_bm25_over_a_dense_index_drops_the_old_vectors(tmp_path, pdfs):
    ingest(pdfs).save(tmp_path / "index")
    ingest(pdfs, retriever={"kind": "bm25"}).save(tmp_path / "index")
    assert not (tmp_path / "index" / "vectors.npy").exists()


@pytest.mark.parametrize("existing", [False, True])
def test_an_interrupted_save_leaves_nothing_that_loads(tmp_path, pdfs, monkeypatch, existing):
    pipeline = ingest(pdfs)
    if existing:
        pipeline.save(tmp_path / "index")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", interrupted)
        with pytest.raises(KeyboardInterrupt):
            pipeline.save(tmp_path / "index")
    with pytest.raises(FileNotFoundError, match="no complete index"):
        Pipeline.load(tmp_path / "index", settings())
    pipeline.save(tmp_path / "index")  # and the folder can be written again
    Pipeline.load(tmp_path / "index", settings())


def test_save_refuses_a_folder_that_holds_something_else(tmp_path, pdfs):
    pipeline = ingest(pdfs)
    before = sorted(p.name for p in pdfs[0].parent.iterdir())
    with pytest.raises(ValueError, match="not an index"):
        pipeline.save(pdfs[0].parent)
    assert sorted(p.name for p in pdfs[0].parent.iterdir()) == before


def test_loading_a_missing_folder_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no complete index"):
        Pipeline.load(tmp_path / "nowhere", settings())


def test_text_with_unicode_line_separators_survives_a_save(tmp_path):
    text = "a wall\u2028a door\u0085a slab\x0ca roof"
    chunk = Chunk(id=stable_id(text), content=text, metadata={})
    bm25 = settings(retriever={"kind": "bm25"})
    Pipeline(bm25, [chunk], None).save(tmp_path / "index")
    assert Pipeline.load(tmp_path / "index", bm25).chunks == [chunk]


def test_an_index_with_lost_chunks_is_refused(tmp_path, pdfs):
    ingest(pdfs, retriever={"kind": "bm25"}).save(tmp_path / "index")
    chunks = tmp_path / "index" / "chunks.jsonl"
    chunks.write_bytes(chunks.read_bytes().split(b"\n")[0] + b"\n")
    with pytest.raises(ValueError, match="damaged"):
        Pipeline.load(tmp_path / "index", settings(retriever={"kind": "bm25"}))


# --- retrieve ---


def test_retrieve_defaults_to_the_settings_top_k(pdfs):
    pipeline = ingest(pdfs, top_k=3)
    assert len(pipeline.retrieve(QUERY)) == 3
    assert len(pipeline.retrieve(QUERY, 1)) == 1


@pytest.mark.parametrize("reranker", [None, RERANKER])
def test_retrieve_refuses_top_k_below_one_and_a_blank_question(pdfs, reranker):
    pipeline = ingest(pdfs, reranker={"model": reranker})
    with pytest.raises(ValueError, match="top_k"):
        pipeline.retrieve(QUERY, 0)
    with pytest.raises(ValueError, match="empty question"):
        pipeline.retrieve("  ")


def test_reranking_reorders_the_first_stage_pool(pdfs):
    plain = ingest(pdfs).retrieve(QUERY, 3)
    pipeline = ingest(pdfs, reranker={"model": RERANKER, "pool": 3}, top_k=2)
    results = pipeline.retrieve(QUERY)
    by_length = sorted((r.chunk.content for r in plain), key=len, reverse=True)
    assert [r.chunk.content for r in results] == by_length[:2]
    assert [r.score for r in results] == [len(text) for text in by_length[:2]]
    assert {r.retriever_type for r in results} == {"dense"}
    assert pipeline.reranker.model.calls == [3]


def test_reranking_still_gives_a_top_k_larger_than_the_pool(pdfs):
    pipeline = ingest(pdfs, reranker={"model": RERANKER, "pool": 2}, top_k=2)
    assert len(pipeline.retrieve(QUERY, 4)) == 4


def test_a_reranker_can_be_added_to_a_saved_index(tmp_path, pdfs):
    ingest(pdfs).save(tmp_path / "index")
    other = settings(reranker={"model": RERANKER})
    best = Pipeline.load(tmp_path / "index", other).retrieve(QUERY, 1)[0]
    assert best.chunk.content == max(PAGES.values(), key=len)


# --- scripts/ingest.py ---


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("ingest_script", ROOT / "scripts" / "ingest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def config(tmp_path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings().model_dump()), encoding="utf-8")
    return path


def test_script_builds_an_index_and_lists_what_it_skipped(tmp_path, pdfs, script, config, capsys):
    folder = pdfs[0].parent
    write_pdf(folder / "SCAN.PDF", None)
    (folder / "NOTICE.md").write_text("not a PDF")
    code = script.main([str(folder), "-o", str(tmp_path / "index"), "--config", str(config)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Ingested 4 files, 4 chunks" in out
    assert "Skipped 1:\n  SCAN.PDF: has no extractable text" in out
    assert "NOTICE" not in out
    Pipeline.load(tmp_path / "index", settings())


def test_script_fails_when_nothing_is_ingested(tmp_path, script, config, capsys):
    write_pdf(tmp_path / "scan.pdf", None)
    code = script.main([str(tmp_path), "-o", str(tmp_path / "index"), "--config", str(config)])
    assert code == 1
    assert "scan.pdf: has no extractable text" in capsys.readouterr().out
    assert not (tmp_path / "index").exists()


def test_script_refuses_a_folder_that_is_not_there(tmp_path, script, capsys):
    with pytest.raises(SystemExit) as stop:
        script.main([str(tmp_path / "nowhere"), "-o", str(tmp_path / "index")])
    assert stop.value.code != 0
    assert "not a folder" in capsys.readouterr().err


@pytest.mark.parametrize("output", ["pdfs", "pdfs/walls.pdf"])
def test_script_refuses_a_bad_output_before_embedding(
    tmp_path, pdfs, script, config, capsys, monkeypatch, output
):
    def embedded(self, texts):
        raise AssertionError("the output folder was not checked first")

    monkeypatch.setattr(HashEmbedder, "embed", embedded)
    args = [str(pdfs[0].parent), "-o", str(tmp_path / output), "--config", str(config)]
    with pytest.raises(SystemExit) as stop:
        script.main(args)
    assert stop.value.code != 0
    assert "not an index folder" in capsys.readouterr().err


def test_script_takes_a_grid_of_one_setup_and_needs_no_key_for_its_reranker(
    tmp_path, pdfs, script, config, capsys, monkeypatch
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    grid = config.with_name("final.yaml")
    vary = {"retriever.kind": ["hybrid"], "reranker.model": ["gpt-5.4-mini"]}
    grid.write_text(yaml.safe_dump({"base": config.name, "vary": vary}), encoding="utf-8")
    args = [str(pdfs[0].parent), "-o", str(tmp_path / "index"), "--config", str(grid)]
    assert script.main(args) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("Setup: ") and f"-gpt-5.4-mini, from {grid}\n" in printed
    Pipeline.load(tmp_path / "index", settings(retriever={"kind": "hybrid"}))


@pytest.mark.parametrize("text", ["chunker: [", "[]", "", "base: nowhere.yaml\nvary: {}"])
def test_script_names_a_wrong_settings_file_in_one_line(
    tmp_path, pdfs, script, config, capsys, text
):
    config.write_text(text, encoding="utf-8")
    args = [str(pdfs[0].parent), "-o", str(tmp_path / "index"), "--config", str(config)]
    assert script.main(args) == 1
    error = capsys.readouterr().err
    assert f"Error: {config} cannot be used" in error and len(error.strip().splitlines()) == 1
    assert not (tmp_path / "index").exists()


def test_script_explains_a_model_that_cannot_be_loaded(
    tmp_path, pdfs, script, config, capsys, monkeypatch
):
    def missing(settings):
        raise OSError("no such model")

    monkeypatch.setattr("mp4.pipeline.build_embedder", missing)
    args = [str(pdfs[0].parent), "-o", str(tmp_path / "index"), "--config", str(config)]
    assert script.main(args) == 1 and "Error: no such model" in capsys.readouterr().err
