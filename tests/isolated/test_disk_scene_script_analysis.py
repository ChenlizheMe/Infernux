"""Disk preflight reuses analysis while retaining source and dependency semantics."""
import ast
from pathlib import Path
import threading
from types import SimpleNamespace as S

import pytest

from infernux.engine import component_restore
from infernux.engine.path_utils import path_key
from infernux.engine.play_mode import PlayModeManager
from infernux.engine.resources_manager import ResourceChangeHandler
from infernux.engine.script_dependency_graph import ScriptDependencyGraph, StaleDependencyGraphTransaction


def finish(iterator):
    while True:
        try:
            next(iterator)
        except StopIteration as result:
            return result.value


@pytest.fixture
def project(tmp_path, monkeypatch):
    assets = tmp_path/'Assets'
    assets.mkdir()
    root = assets/'root.py'
    root.write_text('import importlib\nimportlib.import_module(provider)\n', encoding='utf8')
    paths = [str(root)]
    queries = []
    database = S(catalog_generation=1, get_all_asset_paths=lambda: queries.append(1) or list(paths))
    handler = ResourceChangeHandler(S(get_asset_database=lambda: database), project_path=str(tmp_path), frontend_wake=lambda:None)
    handler.dependency_graph.upsert(root)
    monkeypatch.setattr(PlayModeManager, 'instance', classmethod(lambda _: object()))
    monkeypatch.setattr(component_restore, '_collect_scene_document_python_descriptors',
                        lambda _: (set(), set(), [(None, 'root', {})]))
    monkeypatch.setattr(component_restore, '_decode_python_component_record', lambda *_: ('root', '', '', '', ''))
    monkeypatch.setattr(component_restore, 'resolve_script_from_guid', lambda *_: str(root))
    return handler, database, paths, queries, assets, root


def test_unpublished_unrelated_scripts_are_parsed_once_and_catalog_is_versioned(project, monkeypatch):
    handler, database, paths, queries, assets, _root = project
    for index in range(5):
        path=assets/f'helper{index}.py'
        path.write_text(f'value={index}\n',encoding='utf8')
        paths.append(str(path))
    parse=ast.parse
    parsed=[]
    def tracked(*args,**kwargs):
        parsed.append(kwargs.get('filename'))
        return parse(*args,**kwargs)
    monkeypatch.setattr(ast,'parse',tracked)
    assert handler.prepare_disk_scene_scripts(None,{}) is None
    assert len(parsed)==5 and len(queries)==1
    assert handler.prepare_disk_scene_scripts(None,{}) is None
    assert len(parsed)==5 and len(queries)==1
    added=assets/'new_helper.py'
    added.write_text('value=6\n',encoding='utf8')
    paths.append(str(added));database.catalog_generation+=1
    assert handler.prepare_disk_scene_scripts(None,{}) is None
    assert len(parsed)==6 and len(queries)==2


def test_changed_bytes_reparse_only_that_source(project, monkeypatch):
    handler, _database, _paths, _queries, assets, _root=project
    sources={str(assets/'base.py'):b'class Base: pass\n',str(assets/'derived.py'):b'from base import Base\nclass Derived(Base): pass\n'}
    first=finish(handler._iter_stage_disk_graph(sources))
    parse=ast.parse;parsed=[]
    monkeypatch.setattr(ast,'parse',lambda *args,**kwargs: parsed.append(kwargs.get('filename')) or parse(*args,**kwargs))
    sources[str(assets/'base.py')]=b'class Base:\n    value=2\n'
    second=finish(handler._iter_stage_disk_graph(sources))
    assert parsed==[str(assets/'base.py')]
    assert first.base_revision==second.base_revision
    assert path_key(assets/'derived.py') in {item.path_key for item in second.affected}


def test_new_import_provider_and_inheritance_are_resolved_in_candidate(tmp_path):
    assets=tmp_path/'Assets';assets.mkdir()
    derived=assets/'derived.py';base=assets/'base.py'
    graph=ScriptDependencyGraph(tmp_path)
    graph.upsert(derived,b'from base import Base\nclass Derived(Base): pass\n')
    stage=graph.stage_transaction({base:b'class Base: pass\n'})
    assert set(stage.dependency_paths([derived]))=={path_key(derived),path_key(base)}
    assert path_key(derived) in {item.path_key for item in stage.affected}
    assert graph.module_for_path(base) is None
    graph.commit_transaction(stage)
    assert graph.module_for_path(base) is not None


def test_worker_analysis_does_not_lock_owner_queries_or_publish_cancelled_result(project, monkeypatch):
    handler, _database, _paths, _queries, assets, root=project
    handler.set_frontend_worker_running(True)
    entered,release=threading.Event(),threading.Event()
    parse=ast.parse
    def blocked(*args,**kwargs):
        entered.set()
        assert release.wait(3)
        return parse(*args,**kwargs)
    monkeypatch.setattr(ast,'parse',blocked)
    source=assets/'new_provider.py'
    cursor=handler._iter_stage_disk_graph({str(source):b'value=1\n'})
    pending = next(cursor)
    assert not pending.done()
    worker=threading.Thread(target=lambda:handler.process_script_worker(max_items=1))
    worker.start()
    try:
        assert entered.wait(3)
        # This lookup would wait for the AST worker if it held the live graph lock.
        observed=[]
        query=threading.Thread(target=lambda:observed.append(handler.dependency_graph.module_for_path(root)))
        query.start();query.join(.5)
        assert observed and not query.is_alive()
        assert next(cursor) is pending
        cursor.close()
    finally:
        release.set();worker.join(3)
    assert not worker.is_alive()
    assert handler.dependency_graph.module_for_path(source) is None
    assert handler._disk_graph_candidate is None


def test_cancel_before_worker_skips_analysis(project, monkeypatch):
    handler, _database, _paths, _queries, assets, _root=project
    handler.set_frontend_worker_running(True)
    monkeypatch.setattr(handler.dependency_graph,'stage_transaction',lambda *_:pytest.fail('cancelled work was executed'))
    cursor=handler._iter_stage_disk_graph({str(assets/'new.py'):b'value=1'})
    next(cursor);cursor.close()
    assert not handler._disk_graph_jobs
    handler.process_script_worker(max_items=1)


def test_explicit_module_identity_change_rejects_old_stage(tmp_path):
    (tmp_path/'Assets').mkdir()
    graph=ScriptDependencyGraph(tmp_path)
    path=tmp_path/'Assets'/'provider.py'
    stage=graph.stage_transaction({path:b'value=1\n'})
    graph.register_source(path,'alternate_provider')
    with pytest.raises(StaleDependencyGraphTransaction):
        graph.commit_transaction(stage)
    updated=graph.stage_transaction({path:b'value=1\n'})
    assert updated.upserts[0].module_name=='alternate_provider'
