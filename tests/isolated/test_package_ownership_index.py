"""Package ownership uses observed disk state and immutable VFS generations."""
import json
import os
from types import SimpleNamespace
import uuid

import pytest

@pytest.fixture
def context():
    from infernux.engine import project_context
    return project_context


@pytest.fixture
def packed(tmp_path, monkeypatch):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    from infernux.engine import platform_player_bootstrap as bootstrap
    native = VfsRegistry.instance()._native
    root = tmp_path / 'virtual'
    mount = 'package-cache-' + uuid.uuid4().hex
    reads = []

    class Pack:
        serial = 0

        def stat(self, path):
            raw = native.stat(path)
            if raw is None:
                return None
            # Old wheels do not yet expose Open.generation. This test protocol
            # supplies the publication generation until the next native build;
            # on that build it consumes the real binding unchanged.
            return SimpleNamespace(**{**raw, 'generation': raw.get('generation', self.serial)})

        def read_all(self, path):
            reads.append(path)
            return native.read_all(path)

        def exists(self, path):
            return native.exists(path)

    registry = Pack()
    monkeypatch.setattr(bootstrap, 'mounted_project_vfs', lambda path=None: registry)

    def publish(document):
        if registry.serial:
            assert native.unmount(mount)
        registry.serial += 1
        archive = tmp_path / f'content-{registry.serial}.inxpkg'
        write_streaming_inxpack([('ProjectSettings/InxPlugins.json', json.dumps(document).encode())], archive,
                               force_store=True)
        native.mount_inxpack(str(root), str(archive), 0, True, mount)

    yield root, publish, reads
    native.unmount(mount)


def test_packaged_lookup_reuses_registry_and_uses_nearest_reference(context, packed, monkeypatch):
    root, publish, reads = packed
    publish({'installed': [{'reference': 'vendor/tool'}, {'reference': 'vendor/tool/nested', 'enabled': False}]})
    monkeypatch.setattr(os, 'scandir', lambda path: pytest.fail('Packaged ownership must not walk host ancestors'))
    path = root / 'Packages/vendor/tool/nested/runtime/deep/Actor.pyc'
    with context.using_project_root(str(root)):
        for _ in range(10):
            assert context.package_script_reference(str(path)) == 'vendor/tool/nested'
            assert context.package_script_role(str(path)) == 'runtime'
            assert not context.is_project_component_script(str(path))
    assert len(reads) == 1


def test_same_mount_id_remount_invalidates_registry_and_errors(context, packed):
    root, publish, reads = packed
    path = root / 'Packages/vendor/tool/runtime/Actor.pyc'
    with context.using_project_root(str(root)):
        publish({'installed': [{'reference': 'vendor/tool', 'enabled': False}]})
        assert not context.is_project_component_script(str(path))
        publish({'installed': [{'reference': 'vendor/tool', 'enabled': True}]})
        assert context.is_project_component_script(str(path))
        publish({'installed': {}})
        with pytest.raises(ValueError, match='no installed package list'):
            context.package_script_role(str(path))
    assert len(reads) == 3


def test_editor_nested_manifest_creation_removal_and_corrupt_registry(context, tmp_path, monkeypatch):
    from infernux.engine import platform_player_bootstrap as bootstrap
    monkeypatch.setattr(bootstrap, 'mounted_project_vfs', lambda path=None: None)
    package = tmp_path / 'Packages/vendor/tool'
    directory = package / 'runtime/deep'
    directory.mkdir(parents=True)
    outer = package / 'inx_package.json'
    outer.write_text('{}')
    path = directory / 'Actor.py'
    settings = tmp_path / 'ProjectSettings'
    settings.mkdir()
    (settings / 'InxPlugins.json').write_text('{bad registry')
    nested = package / 'runtime/inx_package.json'
    with context.using_project_root(str(tmp_path)):
        assert context.package_script_role(str(path)) == 'runtime'
        nested.write_text('{}')
        assert context.package_script_role(str(path)) == ''
        nested.unlink()
        assert context.package_script_reference(str(path)) == 'vendor/tool'


def test_editor_same_size_external_registry_edit_restored_timestamp(context, tmp_path, monkeypatch):
    from infernux.engine import platform_player_bootstrap as bootstrap
    monkeypatch.setattr(bootstrap, 'mounted_project_vfs', lambda path=None: None)
    source = tmp_path / 'ProjectSettings/InxPlugins.json'
    source.parent.mkdir()
    source.write_text('{"installed":[{"reference":"tool","enabled":false}]}')
    with context.using_project_root(str(tmp_path)):
        assert context._disabled_package_references(str(tmp_path)) == frozenset({'tool'})
        before = source.stat()
        source.write_text('{"installed":[{"reference":"tool","enabled":true }]}')
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert source.stat().st_size == before.st_size
        assert context._disabled_package_references(str(tmp_path)) == frozenset()


def test_native_same_mount_id_replacement_has_a_new_entry_generation(tmp_path):
    from infernux.core.vfs import VfsRegistry, write_streaming_inxpack
    registry = VfsRegistry()
    root = tmp_path / 'virtual'
    first, second = tmp_path / 'first.inxpkg', tmp_path / 'second.inxpkg'
    write_streaming_inxpack([('registry.json', b'{"value":1}')], first, force_store=True)
    write_streaming_inxpack([('registry.json', b'{"value":2}')], second, force_store=True)
    path = str(root / 'registry.json')
    registry.mount_inxpack(str(root), first, mount_id='same-name')
    try:
        before = registry.stat(path)
        if before.generation == 0:
            pytest.skip('The installed native binding predates opened-entry generation')
        assert registry.unmount('same-name')
        registry.mount_inxpack(str(root), second, mount_id='same-name')
        after = registry.stat(path)
        assert after.mount_id == before.mount_id
        assert after.raw_bytes == before.raw_bytes
        assert after.generation > before.generation
        assert registry.read_all(path) == b'{"value":2}'
    finally:
        registry.clear()
