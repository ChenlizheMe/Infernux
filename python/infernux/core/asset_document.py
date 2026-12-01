"""Known asset documents: JSON while authoring, cooked CBOR in Players."""
from pathlib import Path


def read_asset_document(path: str):
    if Path(path).suffix.casefold() == ".inxdoc":
        from infernux.lib import _Infernux as native

        return native._read_asset_document(str(path))
    from infernux.engine.platform_player_bootstrap import read_project_json

    return read_project_json(path)


def encode_asset_document(document) -> bytes:
    from infernux.lib import _Infernux as native

    return native._encode_asset_document(document)
