"""Animation readers must accept cooked documents that exist only in Content."""

import pytest

from infernux.core.animation_clip import AnimationClip
from infernux.core.animation_clip3d import AnimationClip3D
from infernux.core.anim_state_machine import AnimStateMachine
from infernux.core.animation_timeline import AnimationTimeline
from infernux.core.asset_document import encode_asset_document, read_asset_document
from infernux.core.vfs import VfsRegistry, write_streaming_inxpack


@pytest.mark.parametrize("asset_type", [AnimationClip, AnimationClip3D, AnimStateMachine, AnimationTimeline])
@pytest.mark.parametrize("force_store", [True, False], ids=["stored", "compressed"])
def test_animation_loads_archive_only_cooked_document(tmp_path, monkeypatch, asset_type, force_store):
    project = tmp_path / "VirtualProject"
    path = project / "Library/Artifacts/Document/Motion.inxdoc"
    source = asset_type()
    archive = tmp_path / "Content.inxpkg"
    write_streaming_inxpack(
        [("Library/Artifacts/Document/Motion.inxdoc", encode_asset_document(source.to_dict()))],
        archive,
        force_store=force_store,
    )
    registry = VfsRegistry.instance()
    mount = registry.mount_inxpack(str(project), archive)
    monkeypatch.setenv("_INFERNUX_PLAYER_VFS_PROJECT_ROOT", str(project))
    try:
        assert not path.exists()
        assert read_asset_document(str(path)) == source.to_dict()
        restored = asset_type.load(str(path))
        assert restored is not None
        expected, actual = source.to_dict(), restored.to_dict()
        expected.pop("name", None)
        actual.pop("name", None)
        assert actual == expected
        assert asset_type.load(str(path.with_name("Missing.inxdoc"))) is None
        assert not path.exists()
    finally:
        registry.unmount(mount)
