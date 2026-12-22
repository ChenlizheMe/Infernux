"""Typed Default Forward parameters shared by native render backends."""
from enum import IntEnum

class MSAASamples(IntEnum):
    OFF = 1
    X2 = 2
    X4 = 4
    X8 = 8

class AntiAliasing(IntEnum):
    NONE = 0
    MSAA = 1
    TAA = 2

class DefaultForwardParameters:
    name: str
    shadow_resolution: int
    anti_aliasing: AntiAliasing
    msaa_samples: MSAASamples
