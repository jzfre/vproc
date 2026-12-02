from vproc.store.lancedb_store import Store
import pytest

def _row(id, project, vec, text="x"):
    return {"id": id, "project_id": project, "memory_id": "m", "speaker": "SPEAKER_0",
            "start_ts": 0.0, "end_ts": 1.0, "said_text": text, "on_screen_text": "",
            "embed_text": text, "source_video": "/v.mp4", "frame_path": "", "vector": vec}

def _embed(texts):
    return [[1.0, 0.0] for _ in texts]


def test_vector_search_orders_by_similarity(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    store.add([_row("near", "p", [1.0, 0.0]), _row("far", "p", [0.0, 1.0])])
    hits = store.vector_search([1.0, 0.0], k=2)
    assert hits[0]["id"] == "near"
    assert "_distance" in hits[0]

def test_metadata_prefilter(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    store.add([_row("a", "p1", [1.0, 0.0]), _row("b", "p2", [1.0, 0.0])])
    hits = store.vector_search([1.0, 0.0], k=5, where="project_id = 'p2'")
    assert [h["id"] for h in hits] == ["b"]

def test_search_on_empty_store_returns_empty(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    assert store.vector_search([1.0, 0.0], k=3) == []
    assert store.fts_search("anything", k=3) == []

def test_delete_memory_removes_only_that_memory(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    a = _row("a", "p", [1.0, 0.0]); a["memory_id"] = "keep"
    b = _row("b", "p", [1.0, 0.0]); b["memory_id"] = "drop"
    store.add([a, b])
    store.delete_memory("drop")
    assert [h["id"] for h in store.vector_search([1.0, 0.0], k=5)] == ["a"]

def test_delete_memory_on_empty_store_is_noop(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    store.delete_memory("anything")  # must not raise on a not-yet-created table

def test_delete_memory_scoped_to_project(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    a = _row("a", "alpha", [1.0, 0.0]); a["memory_id"] = "standup"
    b = _row("b", "beta", [1.0, 0.0]); b["memory_id"] = "standup"
    store.add([a, b])
    store.delete_memory("standup", project_id="beta")
    assert [h["id"] for h in store.vector_search([1.0, 0.0], k=5)] == ["a"]

def test_delete_memory_without_project_removes_all(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    a = _row("a", "alpha", [1.0, 0.0]); a["memory_id"] = "standup"
    b = _row("b", "beta", [1.0, 0.0]); b["memory_id"] = "standup"
    store.add([a, b])
    store.delete_memory("standup")
    assert store.vector_search([1.0, 0.0], k=5) == []

def test_table_visible_beyond_table_names_pagination(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    store.add([_row("seg", "p", [1.0, 0.0])])
    # 12 tables sorting before 'segments' push it past table_names()' default limit of 10.
    for i in range(12):
        store.db.create_table("a%02d" % i, data=[{"id": "x", "vector": [1.0, 0.0]}])
    assert "segments" not in store.db.table_names()  # paginated listing hides it
    assert [h["id"] for h in store.vector_search([1.0, 0.0], k=5)] == ["seg"]

def test_table_lookup_does_not_call_table_names(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    store.add([_row("seg", "p", [1.0, 0.0])])
    def boom(*a, **k):
        raise AssertionError("table_names must not be used to locate the table")
    store.db.table_names = boom
    assert store._table() is not None
    assert [h["id"] for h in store.vector_search([1.0, 0.0], k=5)] == ["seg"]

def test_add_tolerates_concurrent_create(tmp_path):
    path = str(tmp_path / "db.lance")
    store = Store(path)
    store.add([_row("a", "p", [1.0, 0.0])])  # table now exists on disk
    # Simulate the race: our _table() check misses it, then create_table reports it exists.
    store._table = lambda: None
    def already_exists(*a, **k):
        raise ValueError("Table 'segments' already exists")
    store.db.create_table = already_exists
    store.add([_row("b", "p", [1.0, 0.0])])  # must fall back to open_table + add
    ids = {h["id"] for h in Store(path).vector_search([1.0, 0.0], k=5)}
    assert ids == {"a", "b"}

def test_delete_memory_keep_ids_preserves_reingested_rows(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    old_a = _row("old_a", "p", [1.0, 0.0]); old_a["memory_id"] = "standup"
    old_b = _row("old_b", "p", [1.0, 0.0]); old_b["memory_id"] = "standup"
    other = _row("other", "p", [1.0, 0.0]); other["memory_id"] = "keep"
    store.add([old_a, old_b, other])
    # re-ingest: add fresh rows first, then delete only the stale ones of this memory.
    new_a = _row("new_a", "p", [1.0, 0.0]); new_a["memory_id"] = "standup"
    new_b = _row("new_b", "p", [1.0, 0.0]); new_b["memory_id"] = "standup"
    store.add([new_a, new_b])
    store.delete_memory("standup", project_id="p", keep_ids=["new_a", "new_b"])
    ids = {h["id"] for h in store.vector_search([1.0, 0.0], k=10)}
    assert ids == {"new_a", "new_b", "other"}

def test_delete_memory_keep_ids_escapes_quotes(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    keep = _row("o'brien", "p", [1.0, 0.0]); keep["memory_id"] = "m1"
    drop = _row("drop", "p", [1.0, 0.0]); drop["memory_id"] = "m1"
    store.add([keep, drop])
    # unescaped, id NOT IN ('o'brien') is a SQL syntax error; escaping keeps o'brien.
    store.delete_memory("m1", keep_ids=["o'brien"])
    assert [h["id"] for h in store.vector_search([1.0, 0.0], k=5)] == ["o'brien"]

def test_delete_memory_empty_keep_ids_deletes_all(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    a = _row("a", "p", [1.0, 0.0]); a["memory_id"] = "m1"
    b = _row("b", "p", [1.0, 0.0]); b["memory_id"] = "m1"
    store.add([a, b])
    store.delete_memory("m1", keep_ids=[])  # empty behaves as today: delete all
    assert store.vector_search([1.0, 0.0], k=5) == []

def test_update_speaker_on_empty_store_returns_zero(tmp_path):
    store = Store(str(tmp_path / "db.lance"))
    assert store.update_speaker("m1", "default", "SPEAKER_00", "X", embed=_embed,
                                embedding_model="model-a") == 0  # no table yet, no raise


def test_update_speaker_renames_only_matching_rows(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([
        {"id": "a", "memory_id": "m1", "project_id": "default", "speaker": "SPEAKER_02",
         "start_ts": 0.0, "end_ts": 1.0, "said_text": "x", "on_screen_text": "",
         "embed_text": "x", "source_video": "v", "frame_path": "", "vector": [1.0, 0.0]},
        {"id": "b", "memory_id": "m1", "project_id": "default", "speaker": "SPEAKER_01",
         "start_ts": 1.0, "end_ts": 2.0, "said_text": "y", "on_screen_text": "",
         "embed_text": "y", "source_video": "v", "frame_path": "", "vector": [0.0, 1.0]},
        {"id": "c", "memory_id": "m2", "project_id": "default", "speaker": "SPEAKER_02",
         "start_ts": 0.0, "end_ts": 1.0, "said_text": "z", "on_screen_text": "",
         "embed_text": "z", "source_video": "v", "frame_path": "", "vector": [1.0, 1.0]},
    ], embedding_model="model-a")
    n = store.update_speaker("m1", "default", "SPEAKER_02", "PATINO, DANIEL", embed=_embed,
                             embedding_model="model-a")
    assert n == 1  # only row "a" matched (memory_id + speaker + project_id)
    rows = {r["id"]: r["speaker"] for r in store._table().to_arrow().to_pylist()}
    assert rows == {"a": "PATINO, DANIEL", "b": "SPEAKER_01", "c": "SPEAKER_02"}
    assert store.update_speaker("m1", "default", "SPEAKER_02", "X", embed=_embed,
                                embedding_model="model-a") == 0  # no longer present

def test_memory_rows_filters_and_strips_vector(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([
        {"id": "a", "memory_id": "m1", "project_id": "default", "speaker": "S1",
         "start_ts": 5.0, "end_ts": 9.0, "said_text": "x", "on_screen_text": "",
         "embed_text": "x", "source_video": "v.mp4", "frame_path": "", "vector": [1.0, 0.0]},
        {"id": "b", "memory_id": "m2", "project_id": "default", "speaker": "S2",
         "start_ts": 0.0, "end_ts": 1.0, "said_text": "y", "on_screen_text": "",
         "embed_text": "y", "source_video": "w.mp4", "frame_path": "", "vector": [0.0, 1.0]},
    ])
    rows = store.memory_rows("m1", "default")
    assert [r["id"] for r in rows] == ["a"]
    assert "vector" not in rows[0]
    assert store.memory_rows("m1", "other-project") == []
    assert store.memory_rows("nope") == []
    assert Store(str(tmp_path / "empty")).memory_rows("m1") == []  # no table yet

def test_all_rows_strips_vector(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([{"id": "a", "memory_id": "m1", "project_id": "default", "speaker": "S1",
                "start_ts": 0.0, "end_ts": 1.0, "said_text": "x", "on_screen_text": "",
                "embed_text": "x", "source_video": "v.mp4", "frame_path": "",
                "vector": [1.0, 0.0]}])
    rows = store.all_rows()
    assert len(rows) == 1 and "vector" not in rows[0]
    assert Store(str(tmp_path / "empty")).all_rows() == []


def test_metadata_queries_return_all_matching_rows_and_escape_filters(tmp_path):
    store = Store(str(tmp_path / "db"))
    rows = [
        {**_row(str(i), "owner's project", [1.0, 0.0]), "memory_id": "Tim's meeting"}
        for i in range(25)
    ]
    rows.append(_row("other", "other project", [0.0, 1.0]))
    store.add(rows)
    selected = store.memory_rows("Tim's meeting", "owner's project")
    assert {r["id"] for r in selected} == {str(i) for i in range(25)}
    assert all("vector" not in r for r in selected)
    assert len(store.all_rows()) == 26
    assert store.memory_rows("' OR true OR memory_id = '") == []
    assert store.memory_rows("Tim's meeting", "' OR true OR project_id = '") == []


def test_embedding_identity_persists_and_rejects_same_dimension_model_change(tmp_path):
    path = str(tmp_path / "db")
    store = Store(path)
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    reopened = Store(path)
    reopened.validate_embedding_model("model-a", dimension=2)
    with pytest.raises(ValueError, match="VPROC_INDEX_PATH"):
        reopened.validate_embedding_model("model-b", dimension=2)
    with pytest.raises(ValueError, match="VPROC_INDEX_PATH"):
        reopened.add([_row("new", "p", [1.0, 0.0])], embedding_model="model-b")
    assert [row["id"] for row in reopened.all_rows()] == ["old"]


def test_legacy_index_allows_metadata_but_rejects_model_dependent_work(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row("legacy", "p", [1.0, 0.0])])
    with pytest.raises(ValueError, match="re-ingest"):
        store.validate_embedding_model("model-a")
    with pytest.raises(ValueError, match="re-ingest"):
        store.vector_search([1.0, 0.0], 1, embedding_model="model-a")
    with pytest.raises(ValueError, match="re-ingest"):
        store.add([_row("new", "p", [1.0, 0.0])], embedding_model="model-a")
    assert [row["id"] for row in store.memory_rows("m", "p")] == ["legacy"]
    assert len(store.all_rows()) == 1


def test_known_index_rejects_unidentified_writes_and_wrong_dimensions(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    with pytest.raises(ValueError, match="model"):
        store.add([_row("unknown", "p", [1.0, 0.0])])
    with pytest.raises(ValueError, match="dimension"):
        store.add([_row("wide", "p", [1.0, 0.0, 0.0])], embedding_model="model-a")
    with pytest.raises(ValueError, match="dimension"):
        store.vector_search([1.0, 0.0, 0.0], 1, embedding_model="model-a")
    assert [row["id"] for row in store.all_rows()] == ["old"]


@pytest.mark.parametrize("metadata", [
    {b"vproc:embedding_model": b"model-a"},
    {b"vproc:embedding_dimension": b"2"},
    {b"vproc:embedding_model": b"", b"vproc:embedding_dimension": b"2"},
    {b"vproc:embedding_model": b" ", b"vproc:embedding_dimension": b"2"},
    {b"vproc:embedding_model": b"model-a", b"vproc:embedding_dimension": b"-2"},
    {b"vproc:embedding_model": b"model-a", b"vproc:embedding_dimension": b"3"},
])
def test_malformed_embedding_metadata_does_not_get_adopted(tmp_path, metadata):
    import pyarrow as pa

    store = Store(str(tmp_path / "db"))
    schema = pa.Table.from_pylist([_row("old", "p", [1.0, 0.0])]).schema
    i = schema.get_field_index("vector")
    schema = schema.set(i, pa.field("vector", pa.list_(pa.float32(), 2)))
    store.db.create_table(store.TABLE, [_row("old", "p", [1.0, 0.0])],
                          schema=schema.with_metadata(metadata))
    with pytest.raises(ValueError, match="metadata"):
        store.validate_embedding_model("model-a")
    assert [row["id"] for row in store.all_rows()] == ["old"]


def test_replace_memory_commits_one_scoped_row_change(tmp_path, monkeypatch):
    from lancedb.table import LanceTable

    # Isolate the row transaction from optional FTS index commits.
    monkeypatch.setattr(LanceTable, "create_fts_index", lambda *args, **kwargs: None)
    store = Store(str(tmp_path / "db"))
    store.add([_row("same", "owner's project", [1.0, 0.0], "old"),
               _row("stale", "owner's project", [1.0, 0.0]),
               _row("other-project", "other", [1.0, 0.0]),
               {**_row("other-memory", "owner's project", [1.0, 0.0]), "memory_id": "keep"}],
              embedding_model="model-a")
    before = store._table().version
    store.replace_memory("m", "owner's project", [
        _row("same", "owner's project", [0.0, 1.0], "updated"),
        _row("new", "owner's project", [0.0, 1.0]),
    ], embedding_model="model-a")
    assert store._table().version == before + 1
    rows = {row["id"]: row for row in store.all_rows()}
    assert set(rows) == {"same", "new", "other-project", "other-memory"}
    assert rows["same"]["said_text"] == "updated"
    store.validate_embedding_model("model-a", dimension=2)


def test_failed_lance_replacement_preserves_old_rows_and_version(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    before = store._table().version
    # This reaches Lance's real schema conversion; no mutation may precede it.
    bad = {**_row("new", "p", [1.0, 0.0]), "start_ts": "not a number"}
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        store.replace_memory("m", "p", [bad], embedding_model="model-a")
    reopened = Store(str(tmp_path / "db"))
    assert reopened._table().version == before
    assert [row["id"] for row in reopened.all_rows()] == ["old"]


@pytest.mark.parametrize("rows", [
    [],
    [_row("new", "wrong-project", [1.0, 0.0])],
    [{**_row("new", "p", [1.0, 0.0]), "memory_id": "wrong-memory"}],
    [_row("new", "p", [1.0, 0.0]), _row("new", "p", [1.0, 0.0])],
    [_row("", "p", [1.0, 0.0])],
    [_row("new", "p", [])],
    [_row("new", "p", [float("nan"), 0.0])],
    [_row("new", "p", [float("inf"), 0.0])],
])
def test_replace_memory_rejects_invalid_rows_without_touching_previous_data(tmp_path, rows):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    before = store._table().version
    with pytest.raises(ValueError):
        store.replace_memory("m", "p", rows, embedding_model="model-a")
    assert store._table().version == before
    assert [row["id"] for row in store.all_rows()] == ["old"]


def test_replace_memory_rejects_cross_scope_id_collision(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0]), _row("taken", "other", [1.0, 0.0])],
              embedding_model="model-a")
    before = store._table().version
    with pytest.raises(ValueError, match="id"):
        store.replace_memory("m", "p", [_row("taken", "p", [1.0, 0.0])], "model-a")
    assert store._table().version == before
    assert {row["id"] for row in store.all_rows()} == {"old", "taken"}


def test_replace_memory_on_new_store_records_identity(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.replace_memory("m", "p", [_row("new", "p", [1.0, 0.0])], "model-a")
    store.validate_embedding_model("model-a", dimension=2)
    assert [row["id"] for row in store.all_rows()] == ["new"]


def test_fts_rebuild_failure_does_not_report_committed_replacement_as_failed(tmp_path, monkeypatch, caplog):
    from lancedb.table import LanceTable

    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    def fail_fts(*args, **kwargs):
        raise RuntimeError("could contain transcript content")
    monkeypatch.setattr(LanceTable, "create_fts_index", fail_fts)
    store.replace_memory("m", "p", [_row("new", "p", [1.0, 0.0])], "model-a")
    assert [row["id"] for row in store.all_rows()] == ["new"]
    assert "FTS" in caplog.text
    assert "could contain transcript content" not in caplog.text


@pytest.mark.parametrize("operation", ["add", "replace", "delete", "rename"])
def test_all_store_mutations_respect_another_writer(tmp_path, operation):
    from vproc.errors import IndexBusyError

    path = str(tmp_path / "db")
    owner, contender = Store(path), Store(path)
    owner.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    actions = {
        "add": lambda: contender.add([_row("new", "p", [1.0, 0.0])], embedding_model="model-a"),
        "replace": lambda: contender.replace_memory("m", "p", [_row("new", "p", [1.0, 0.0])], "model-a"),
        "delete": lambda: contender.delete_memory("m", "p"),
        "rename": lambda: contender.update_speaker("m", "p", "SPEAKER_0", "Renamed", embed=_embed,
                                                   embedding_model="model-a"),
    }
    before = owner._table().version
    with owner.write_lock():
        with pytest.raises(IndexBusyError):
            actions[operation]()
        # Readers remain usable while a writer stages replacement data.
        assert [row["id"] for row in contender.memory_rows("m", "p")] == ["old"]
    assert owner._table().version == before
    assert owner.memory_rows("m", "p")[0]["speaker"] == "SPEAKER_0"


def test_replace_memory_rejects_duplicate_existing_ids(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row("same", "p", [1.0, 0.0]), _row("same", "p", [1.0, 0.0])],
              embedding_model="model-a")
    before = store._table().version
    with pytest.raises(ValueError, match="id"):
        store.replace_memory("m", "p", [_row("same", "p", [0.0, 1.0])], "model-a")
    assert store._table().version == before
    assert len(store.all_rows()) == 2


def test_embedding_identity_rejects_nonfloating_vector_storage(tmp_path):
    import pyarrow as pa

    store = Store(str(tmp_path / "db"))
    row = _row("old", "p", [1, 0])
    schema = pa.Table.from_pylist([row]).schema
    schema = schema.set(schema.get_field_index("vector"), pa.field("vector", pa.list_(pa.int32(), 2)))
    schema = schema.with_metadata({b"vproc:embedding_model": b"model-a",
                                   b"vproc:embedding_dimension": b"2"})
    store.db.create_table(store.TABLE, [row], schema=schema)
    with pytest.raises(ValueError, match="metadata"):
        store.validate_embedding_model("model-a")


def test_fts_search_failure_warns_without_logging_query_or_transcript(tmp_path, monkeypatch, caplog):
    from lancedb.table import LanceTable

    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    original = LanceTable.search
    def fail_fts(self, *args, **kwargs):
        if kwargs.get("query_type") == "fts":
            raise RuntimeError("private transcript text")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(LanceTable, "search", fail_fts)
    assert store.fts_search("private query text", 1) == []
    assert store.vector_search([1.0, 0.0], 1, embedding_model="model-a")[0]["id"] == "old"
    assert "FTS" in caplog.text
    assert "private query text" not in caplog.text
    assert "private transcript text" not in caplog.text


@pytest.mark.parametrize("operation", ["add", "replace"])
def test_zero_embedding_cannot_replace_or_append_to_valid_memory(tmp_path, operation):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    before = store._table().version
    bad = _row("zero", "p", [0.0, -0.0])
    with pytest.raises(ValueError, match="nonzero"):
        if operation == "add":
            store.add([bad], embedding_model="model-a")
        else:
            store.replace_memory("m", "p", [bad], embedding_model="model-a")
    assert store._table().version == before
    assert [r["id"] for r in store.memory_rows("m", "p")] == ["old"]


@pytest.mark.parametrize("embedding_model", [None, "model-a"])
def test_zero_query_embedding_is_an_error_not_empty_results(tmp_path, embedding_model):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1.0, 0.0])], embedding_model="model-a")
    with pytest.raises(ValueError, match="nonzero"):
        store.vector_search([0.0, -0.0], 1, embedding_model=embedding_model)


@pytest.mark.parametrize("magnitude", [1e300, 1e20, 1e-30, 1e-300])
@pytest.mark.parametrize("model", [None, "model-a"])
def test_finite_embedding_scale_does_not_corrupt_cosine_search(tmp_path, magnitude, model):
    import math

    store = Store(str(tmp_path / "db"))
    original = [_row("near", "p", [magnitude, magnitude]),
                _row("far", "p", [-magnitude, magnitude])]
    store.add(original, embedding_model=model)
    # Caller-owned rows remain unchanged; the stored representation is unit length.
    assert original[0]["vector"] == [magnitude, magnitude]
    rows = store._table().to_arrow().to_pylist()
    assert all(math.hypot(*r["vector"]) == pytest.approx(1., abs=1e-6) for r in rows)
    for query in ([1., 1.], [magnitude, magnitude]):
        hits = store.vector_search(query, 2, embedding_model=model)
        assert [h["id"] for h in hits] == ["near", "far"]
        assert hits[0]["_distance"] == pytest.approx(0., abs=1e-6)
        assert hits[1]["_distance"] == pytest.approx(1., abs=1e-6)


def test_replacement_normalizes_vectors_and_keeps_identity(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row("old", "p", [1., 0.])], embedding_model="model-a")
    store.replace_memory("m", "p", [_row("new", "p", [1e-300, 0.])], "model-a")
    store.validate_embedding_model("model-a", 2)
    hit = store.vector_search([1e300, 0.], 1, embedding_model="model-a")[0]
    assert hit["id"] == "new" and hit["_distance"] == pytest.approx(0.)


def test_query_normalization_works_with_existing_unnormalized_vectors(tmp_path):
    store = Store(str(tmp_path / "db"))
    # Simulate a pre-normalization index with ordinary finite vectors.
    store._create_table([_row("old", "p", [3., 4.])], "model-a", 2)
    before = store._table().version
    hit = store.vector_search([3e200, 4e200], 1, embedding_model="model-a")[0]
    assert hit["_distance"] == pytest.approx(0., abs=1e-6)
    assert store._table().version == before  # reads do not migrate existing indexes


def _spoken_row(id, speaker, embed_text, vec=(1.0, 0.0)):
    return {**_row(id, "p", list(vec), "hello"), "speaker": speaker, "embed_text": embed_text}


def test_rename_makes_the_new_name_searchable_and_reembeds(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([
        _spoken_row("a", "SPEAKER_02", "[SCREEN]\nSPEAKER_02 slide\n[SPOKEN]\n"
                                       "SPEAKER_02 (00:05): hello\nSPEAKER_02 (01:10): again"),
        _spoken_row("b", "SPEAKER_01", "[SCREEN]\n\n[SPOKEN]\nSPEAKER_01 (00:09): SPEAKER_02 (00:05): quoted"),
    ], embedding_model="model-a")
    seen = []

    def embed(texts):
        seen.extend(texts)
        return [[0.0, 2.0] for _ in texts]

    assert store.update_speaker("m", "p", "SPEAKER_02", "Daniela", embed=embed,
                                embedding_model="model-a") == 1
    rows = {row["id"]: row for row in store.all_rows()}
    assert rows["a"]["speaker"] == "Daniela"
    # Only the line labels change: on-screen text keeps what the slide showed.
    assert rows["a"]["embed_text"] == ("[SCREEN]\nSPEAKER_02 slide\n[SPOKEN]\n"
                                       "Daniela (00:05): hello\nDaniela (01:10): again")
    assert seen == [rows["a"]["embed_text"]]
    vectors = {row["id"]: row["vector"] for row in store._table().to_arrow().to_pylist()}
    assert vectors["a"] == pytest.approx([0.0, 1.0])  # replaced and normalized
    # Another speaker's row is untouched, including a quoted label inside its words.
    assert rows["b"]["embed_text"].endswith("SPEAKER_01 (00:09): SPEAKER_02 (00:05): quoted")
    assert vectors["b"] == pytest.approx([1.0, 0.0])
    assert [hit["id"] for hit in store.fts_search("Daniela", 5)] == ["a"]
    assert store.vector_search([0.0, 1.0], 1, embedding_model="model-a")[0]["id"] == "a"


def test_rename_rewrites_labels_left_by_an_older_rename(tmp_path):
    store = Store(str(tmp_path / "db"))
    # An older version renamed SPEAKER_02 to Bob in `speaker` only.
    store.add([_spoken_row("a", "Bob", "[SCREEN]\n\n[SPOKEN]\nSPEAKER_02 (00:05): hello")],
              embedding_model="model-a")
    assert store.update_speaker("m", "p", "Bob", "Robert", embed=_embed, embedding_model="model-a",
                                labels=("SPEAKER_02",)) == 1
    assert store.all_rows()[0]["embed_text"].endswith("Robert (00:05): hello")


@pytest.mark.parametrize("embed", [
    lambda texts: (_ for _ in ()).throw(RuntimeError("backend down")),
    lambda texts: [],
    lambda texts: [[1.0, 0.0, 0.0] for _ in texts],
])
def test_rename_changes_nothing_when_embedding_fails(tmp_path, embed):
    from vproc.errors import IndexCompatibilityError

    store = Store(str(tmp_path / "db"))
    store.add([_spoken_row("a", "SPEAKER_0", "[SCREEN]\n\n[SPOKEN]\nSPEAKER_0 (00:05): hello")],
              embedding_model="model-a")
    before = store._table().version
    with pytest.raises((RuntimeError, ValueError, IndexCompatibilityError)):
        store.update_speaker("m", "p", "SPEAKER_0", "Ada", embed=embed, embedding_model="model-a")
    assert store._table().version == before
    assert store.all_rows()[0]["speaker"] == "SPEAKER_0"


def test_rename_refuses_another_embedding_model_before_embedding(tmp_path):
    from vproc.errors import IndexCompatibilityError

    store = Store(str(tmp_path / "db"))
    store.add([_row("a", "p", [1.0, 0.0])], embedding_model="model-a")

    def embed(texts):
        raise AssertionError("must not embed with a model the index was not built with")

    with pytest.raises(IndexCompatibilityError):
        store.update_speaker("m", "p", "SPEAKER_0", "Ada", embed=embed, embedding_model="model-b")


def test_rename_refuses_an_id_shared_with_a_row_outside_the_rename(tmp_path):
    store = Store(str(tmp_path / "db"))
    other = {**_row("x", "p", [0.0, 1.0], "theirs"), "memory_id": "m2", "speaker": "SPEAKER_9"}
    store.add([_row("x", "p", [1.0, 0.0], "mine"), other], embedding_model="model-a")
    before = store._table().version
    with pytest.raises(ValueError, match="not unique"):
        store.update_speaker("m", "p", "SPEAKER_0", "Ada", embed=_embed, embedding_model="model-a")
    assert store._table().version == before
    assert sorted(row["said_text"] for row in store.all_rows()) == ["mine", "theirs"]


def test_rename_on_a_legacy_index_relabels_without_embedding(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_spoken_row("a", "SPEAKER_0", "[SCREEN]\n\n[SPOKEN]\nSPEAKER_0 (00:05): hello", (3.0, 4.0))])

    def embed(texts):
        raise AssertionError("a legacy index has no model to embed with")

    assert store.update_speaker("m", "p", "SPEAKER_0", "Ada", embed=embed, embedding_model="any") == 1
    row = store._table().to_arrow().to_pylist()[0]
    assert row["speaker"] == "Ada" and row["embed_text"].endswith("Ada (00:05): hello")
    assert row["vector"] == pytest.approx([0.6, 0.8])  # as stored by add
    assert [hit["id"] for hit in store.fts_search("Ada", 5)] == ["a"]


def test_rename_leaves_silent_slides_with_their_placeholder_label(tmp_path):
    store = Store(str(tmp_path / "db"))
    slide = {**_row("slide", "p", [0.0, 1.0], ""), "embed_text": "[SCREEN]\nAgenda\n[SPOKEN]\n"}
    store.add([_row("talk", "p", [1.0, 0.0], "hello"), slide], embedding_model="model-a")
    seen = []
    assert store.update_speaker("m", "p", "SPEAKER_0", "Ada", embedding_model="model-a",
                                embed=lambda texts: seen.extend(texts) or _embed(texts)) == 1
    assert {row["id"]: row["speaker"] for row in store.all_rows()} == {"talk": "Ada", "slide": "SPEAKER_0"}
    assert len(seen) == 1
    # Only slides left under the label: nothing to rename.
    assert store.update_speaker("m", "p", "SPEAKER_0", "Bo", embed=_embed, embedding_model="model-a") == 0


def test_relabel_only_touches_the_trailing_spoken_section():
    from vproc.store.lancedb_store import relabel_spoken

    text = "[SCREEN]\nAgenda\n[SPOKEN]\nSPEAKER_02 (00:05): slide text\n[SPOKEN]\nSPEAKER_02 (00:09): hi"
    assert relabel_spoken(text, {"SPEAKER_02"}, "Daniela") == (
        "[SCREEN]\nAgenda\n[SPOKEN]\nSPEAKER_02 (00:05): slide text\n[SPOKEN]\nDaniela (00:09): hi")
    assert relabel_spoken("no markers", {"SPEAKER_02"}, "Daniela") == "no markers"


def test_rename_updates_every_row_of_a_large_memory(tmp_path):
    store = Store(str(tmp_path / "db"))
    store.add([_row(str(i), "p", [1., 0.]) for i in range(25)], embedding_model="m")
    assert store.update_speaker("m", "p", "SPEAKER_0", "Ada", embed=_embed, embedding_model="m") == 25
    assert {r["speaker"] for r in store.memory_rows("m", "p")} == {"Ada"}
    assert len(store.all_rows()) == 25


def test_memory_summaries_stream_projected_metadata_and_scope_to_project(tmp_path, monkeypatch):
    from lancedb.query import LanceEmptyQueryBuilder

    store = Store(str(tmp_path / "db"))
    assert store.memory_summaries() == []
    rows = [{**_row(str(i), "owner's project", [1., 0.]),
             "memory_id": "meeting", "speaker": "Ada" if i % 2 else "Bo",
             "end_ts": float(i + 1)} for i in range(1100)]
    rows += [{**_row("other-memory", "owner's project", [1., 0.]),
              "memory_id": "aaa", "end_ts": 5.},
             _row("other-project", "default", [1., 0.])]
    store.add(rows, embedding_model="m")
    original = LanceEmptyQueryBuilder.to_batches
    batch_counts = []

    def checked_batches(self, *args, **kwargs):
        batches = original(self, *args, **kwargs)
        for batch in batches:
            assert set(batch.schema.names) == {"memory_id", "speaker", "end_ts"}
            assert batch.num_rows <= 1024
            batch_counts.append(batch.num_rows)
            yield batch

    monkeypatch.setattr(LanceEmptyQueryBuilder, "to_batches", checked_batches)
    assert store.memory_summaries("owner's project") == [
        {"memory_id": "aaa", "segment_count": 1, "duration_s": 5., "speakers": ["SPEAKER_0"]},
        {"memory_id": "meeting", "segment_count": 1100, "duration_s": 1100., "speakers": ["Ada", "Bo"]},
    ]
    assert len(batch_counts) >= 2 and sum(batch_counts) == 1101
    assert store.memory_summaries("' OR true OR project_id = '") == []


def test_existing_underflowed_index_cannot_return_nonfinite_similarity(tmp_path):
    from vproc.errors import IndexCompatibilityError

    store = Store(str(tmp_path / "db"))
    # Old versions accepted values whose float32 squared norm underflows to zero.
    store._create_table([_row("bad", "p", [1e-30, 0.])], "model-a", 2)
    with pytest.raises(IndexCompatibilityError, match="re-ingest"):
        store.vector_search([1., 0.], 1, embedding_model="model-a")
