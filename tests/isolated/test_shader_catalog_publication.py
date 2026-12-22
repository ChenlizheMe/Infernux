"""Shader pickers consume accepted metadata; standalone source discovery stays CPU-only."""
from types import SimpleNamespace as S

import pytest

from infernux.core import _shader_catalog as catalog


class Database:
    def __init__(self, rows):
        self.rows = rows
        self.query_generation = 1
        self.calls = 0

    def _get_shader_source_catalog(self):
        self.calls += 1
        return self.query_generation, list(self.rows)


def source(name, domain="mesh", *, hidden=False, path=None):
    return dict(shader_id=name, path=path or f"/project/Assets/{name}.frag.py",
                domain=domain, hidden=hidden)


@pytest.fixture(autouse=True)
def state(monkeypatch):
    import infernux.lib as native
    current = [None]
    monkeypatch.setattr(native, "AssetRegistry", S(instance=lambda: S(get_asset_database=lambda: current[0])))
    monkeypatch.setattr(catalog, "_published_catalog_revision", None)
    monkeypatch.setattr(catalog, "_published_shader_rows", None)
    monkeypatch.setattr(catalog, "_shader_property_generation", 0)
    monkeypatch.setattr(catalog, "_shader_catalog_cache", {})
    catalog._read_source_shader_metadata_revision.cache_clear()
    yield current
    catalog._read_source_shader_metadata_revision.cache_clear()


def test_published_picker_batches_stages_without_walk_or_source_reads(state, monkeypatch):
    state[0] = db = Database([source("z"), source("hidden", hidden=True), source("post", "fullscreen"),
                              source("A"), source("vertex", "vertex", path="/engine/deform.vert.py")])
    def forbidden(*_args, **_kwargs):
        pytest.fail("Published picker touched a source or walked roots")
    monkeypatch.setattr(catalog, "_get_shader_search_roots", forbidden)
    monkeypatch.setattr(catalog, "_read_source_shader_metadata", forbidden)
    monkeypatch.setattr(catalog, "_read_compiled_shader_metadata", forbidden)
    assert catalog.get_shader_candidates(".frag") == [("A", "A"), ("z", "z")]
    assert catalog.get_shader_candidates(".vert") == [("vertex", "vertex")]
    assert catalog.get_shader_candidates(".frag", domain="fullscreen") == [("post", "post")]
    assert catalog.get_shader_candidates(".frag", domain="mesh") == [("A", "A"), ("z", "z")]
    assert db.calls == 1


def test_conflicting_hidden_or_other_domain_id_stays_ambiguous(state):
    state[0] = Database([source("same"), source("same", hidden=True, path="/engine/duplicate.frag.py"),
                         source("cross"), source("cross", "fullscreen", path="/engine/cross.frag.py")])
    assert catalog.get_shader_candidates(".frag") == [("(No shaders found)", "")]
    assert catalog.get_shader_candidates(".frag", domain="fullscreen") == []
    assert catalog._get_shader_catalog(".frag")["paths"] == {"same": None, "cross": None}


def test_publication_refreshes_caller_cache_and_generation_without_python_bump(state):
    state[0] = db = Database([source("old")])
    local = {}
    assert catalog.get_shader_candidates(".frag", local) == [("old", "old")]
    old = catalog.get_shader_property_generation()
    db.rows = [source("new"), source("invisible", hidden=True)]
    # An unaccepted draft must not alter choices, even if its source has changed.
    assert catalog.get_shader_candidates(".frag", local) == [("old", "old")]
    db.query_generation += 1
    assert catalog.get_shader_property_generation() > old
    assert catalog.get_shader_candidates(".frag", local) == [("new", "new")]
    assert db.calls == 2
    db.rows[0]["hidden"] = True
    db.query_generation += 1
    assert catalog.get_shader_candidates(".frag", local) == [("(No shaders found)", "")]
    db.rows = [source("new", "fullscreen", path="/project/Packages/moved.frag.py")]
    db.query_generation += 1
    assert catalog.get_shader_candidates(".frag", local) == [("(No shaders found)", "")]
    assert catalog.get_shader_candidates(".frag", local, domain="fullscreen") == [("new", "new")]
    assert catalog._get_shader_catalog(".frag")["paths"]["new"] == "/project/Packages/moved.frag.py"


def test_switching_database_and_explicit_bump_invalidate_metadata(state):
    state[0] = Database([source("first")])
    local = {}
    assert catalog.get_shader_candidates(".frag", local) == [("first", "first")]
    state[0] = db = Database([source("second")])
    assert catalog.get_shader_candidates(".frag", local) == [("second", "second")]
    catalog.bump_shader_property_generation()
    assert catalog.get_shader_candidates(".frag", local) == [("second", "second")]
    assert db.calls == 2


def test_standalone_tools_keep_source_only_domains_and_conflicts(state, tmp_path, monkeypatch):
    rows = [("z.frag.py", "surface", "z"), ("A.frag.py", "surface", "A"),
            ("post.frag.py", "fullscreen", "post"), ("deform.vert.py", "vert", "deform"),
            ("conflict1.frag.py", "surface", "duplicate"), ("conflict2.frag.py", "surface", "duplicate")]
    for name, base, identity in rows:
        (tmp_path/name).write_text(f"import infernux.shader as shader\nclass Test(shader.{base}):\n    shader_id = {identity!r}\n", encoding="utf8")
    monkeypatch.setattr(catalog, "_get_shader_search_roots", lambda: [str(tmp_path)])
    monkeypatch.setattr(catalog, "_read_compiled_shader_metadata", lambda _: None)
    assert catalog.get_shader_candidates(".frag") == [("A", "A"), ("z", "z")]
    assert catalog.get_shader_candidates(".frag", domain="fullscreen") == [("post", "post")]
    assert catalog.get_shader_candidates(".vert") == [("deform", "deform")]
    assert catalog._get_shader_catalog(".frag")["paths"]["duplicate"] is None


def test_bulk_generation_is_taken_from_same_publication_as_rows(state):
    db = Database([source("accepted")])
    def publish_during_read():
        db.query_generation = 2
        db.calls += 1
        return 2, list(db.rows)
    db._get_shader_source_catalog = publish_during_read
    state[0] = db
    local = {}
    assert catalog.get_shader_candidates(".frag", local) == [("accepted", "accepted")]
    assert catalog.get_shader_candidates(".frag", local) == [("accepted", "accepted")]
    assert db.calls == 1
