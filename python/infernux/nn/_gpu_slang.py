"""Sources shared by the built-in Slang compute kernels."""

from functools import cache
from importlib.resources import files


@cache
def builtin_slang(name: str) -> str:
    return files(__package__).joinpath("slang", f"{name}.slang").read_text(encoding="utf-8")
