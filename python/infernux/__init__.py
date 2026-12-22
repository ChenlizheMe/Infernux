"""Public Python package for the Infernux engine."""

# Windows can resolve an incorrectly cased package directory. Fail before any
# native types or registries are loaded instead of creating a second engine.
if __name__ != "infernux":
    raise ImportError("The engine package is named 'infernux'; use lowercase imports.")

import importlib

from infernux.version import ENGINE_VERSION

__version__ = ENGINE_VERSION

# ── Runtime API (used by game scripts) ─────────────────────────────
from infernux.engine import release_engine, run_headless, Engine, LogLevel
from infernux.application import Application
from infernux.quality_settings import QualitySettings
from infernux.screen import Insets, Rect, RectOffset, Screen
from infernux.acceptance import RuntimeAcceptance, RuntimeAcceptanceManifest, RuntimeAcceptanceTest
from infernux.math import Vector2, Vector3, vec4f, quatf, vector2, vector3, vector4, quaternion
from infernux import components as _components_module
from infernux.components import serialized_field
from infernux.components import *
from infernux import core
from infernux.core import *
# Texture addressing and animation wrapping are different Unity concepts.
# Keep the animation enum public under WrapMode, without a star-import clash.
from infernux.core import WrapMode as TextureWrapMode
from infernux.graph.ramp import WrapMode, WeightedMode
from infernux.lib import (
    AudioEngine,
    Component,
    GameObject,
    LineAlignment,
    LineColorKey,
    LineCurveWrapMode,
    LineGradientMode,
    LineTextureMode,
    LineWidthKey,
    PrimitiveType,
    PhysicsBackend,
    Random,
    RandomState,
    Space,
    Transform,
)
from infernux.debug import Debug, debug, log, log_warning, log_error, log_exception
from infernux import scene
from infernux.scene import GameObjectQuery, LayerMask, SceneManager
from infernux.world import World, WorldManager, WorldSnapshot
from infernux.timing import Time
from infernux.mathf import Mathf
from infernux.ui import (
    UICanvas, UIFrame, UILayoutElement, UIGroup, UIProgressBar, UISlider, UIText, UIImage,
    UIRawImage, UIButton, UIEvent, UIEvent1,
)
from infernux.coroutine import (
    Coroutine,
    WaitForSeconds,
    WaitForSecondsRealtime,
    WaitForEndOfFrame,
    WaitForFrames,
    WaitForFixedUpdate,
    WaitUntil,
    WaitWhile,
)
from infernux.batch import (
    batch_read,
    batch_write,
    create_batch_handle,
    create_component_batch_handle,
)
from infernux.channel import Channel, load, store, load as channel_load, store as channel_store
from infernux.core.vfs import VfsRegistry, VfsStat, prune_unreachable_assets, write_streaming_inxpack
from infernux.components.fields import FormerlySerializedAs as formerly_serialized_as
_DTYPE_EXPORTS = frozenset({
    "DType", "QuantizationSpec", "float16", "float32", "float64", "tf32", "bfloat16",
    "float8_e4m3fn", "float8_e5m2", "int8", "uint8", "int16", "uint16", "int32",
    "uint32", "int64", "uint64", "int4", "uint4", "nf4", "bool_", "complex64",
})
from infernux.instantiate import Instantiate, Destroy
from infernux.lifecycle import InxPreload, PreloadContext


def __getattr__(name: str):
    """Lazily expose optional JIT helpers without loading them at startup.

    This keeps Numba out of ordinary star-import paths while still supporting:

        from infernux import compute
        from infernux import jit
    """
    if name in _DTYPE_EXPORTS:
        value = getattr(importlib.import_module("infernux.nn.dtypes"), name)
        globals()[name] = value
        return value
    if name == "RenderStack":
        from infernux.renderstack import RenderStack
        globals()[name] = RenderStack
        return RenderStack
    if name in {"jit", "compute"}:
        return importlib.import_module(f"infernux.{name}")
    if name in {"buffer", "Buffer"}:
        compute_module = importlib.import_module("infernux.compute")
        value = getattr(compute_module, name)
        globals()[name] = value
        return value
    if name in {"Tensor", "tensor", "as_tensor", "from_buffer", "from_dlpack"}:
        nn_module = importlib.import_module("infernux.nn")
        value = getattr(nn_module, name)
        globals()[name] = value
        return value
    if name in {
        "warmup",
        "JIT_AVAILABLE",
    }:
        jit_module = importlib.import_module("infernux.jit")
        return getattr(jit_module, name)
    if name in {
        "components",
        "editor",
        "input",
        "lifecycle",
        "nn",
        "physics",
        "rendergraph",
        "renderstack",
        "resources",
        "sim",
        "ui",
    }:
        module = importlib.import_module(f"infernux.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'infernux' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _DTYPE_EXPORTS)


# ── Public game-scripting API surface ──────────────────────────────
# Curated list: only symbols commonly needed in game scripts.
# Internal / advanced helpers stay accessible via their submodules
# (e.g. ``from infernux.debug import debug``).
__all__ = [
    "__version__",
    "editor",
    "sim",
    "RenderStack",
    # Engine
    "Engine",
    "Application",
    "QualitySettings",
    "World",
    "WorldManager",
    "Screen",
    "Rect",
    "RectOffset",
    "Insets",
    "RuntimeAcceptance",
    "RuntimeAcceptanceManifest",
    "RuntimeAcceptanceTest",
    "LogLevel",
    "release_engine",
    "run_headless",
    # Math
    "Vector2",
    "Vector3",
    "vec4f",
    "quatf",
    "vector2",
    "vector3",
    "vector4",
    "quaternion",
    # Game Objects
    "GameObject",
    "Transform",
    "Component",
    "Space",
    "PhysicsBackend",
    "PrimitiveType",
    "Random",
    "RandomState",
    "LineAlignment",
    "LineColorKey",
    "LineCurveWrapMode",
    "LineGradientMode",
    "LineTextureMode",
    "LineWidthKey",
    # Components — user-facing
    "InxComponent",
    "serialized_field",
    "int_field",
    "list_field",
    "component_field",
    "component_list_field",
    "hide_field",
    "InspectorSpace",
    "FieldType",
    "Color",
    "AnimationCurve",
    "Keyframe",
    "WrapMode",
    "TextureWrapMode",
    "WeightedMode",
    "Gradient",
    "GradientKey",
    "GameObjectRef",
    "MaterialRef",
    "ComponentRef",
    "PrefabRef",
    "SerializableObject",
    "DataAsset",
    # Builtin components
    "Light",
    "MeshRenderer",
    "LineRenderer",
    "TrailRenderer",
    "SkinnedMeshRenderer",
    "SkeletonInstance",
    "Camera",
    "Collider",
    "BoxCollider",
    "SphereCollider",
    "CapsuleCollider",
    "CylinderCollider",
    "MeshCollider",
    "HeightfieldCollider",
    "PhysicsBody",
    "Rigidbody",
    "RigidbodyConstraints",
    "CollisionDetectionMode",
    "RigidbodyInterpolation",
    "HingeJoint",
    "SixDOFJoint",
    "JointMotion",
    "SwingTwistJoint",
    "JointMotorMode",
    "JointSwingType",
    "FixedJoint",
    "Ragdoll",
    "DistanceJoint",
    "SliderJoint",
    "AudioSource",
    "AudioListener",
    "AudioEngine",
    "SpriteRenderer",
    "SpriteAnimator",
    "SkeletalAnimator",
    "RuntimeAcceptanceRunner",
    # UI components
    "UICanvas",
    "UIFrame",
    "UILayoutElement",
    "UIGroup",
    "UIProgressBar",
    "UISlider",
    "UIText",
    "UIImage",
    "UIRawImage",
    "UIButton",
    "UIEvent",
    "UIEvent1",
    # Explicit early-import lifecycle used by project and plugin scripts
    "InxPreload",
    "PreloadContext",
    # Decorators
    "require_component",
    "disallow_multiple",
    "execute_in_edit_mode",
    "add_component_menu",
    "icon",
    "help_url",
    "RequireComponent",
    "DisallowMultipleComponent",
    "ExecuteInEditMode",
    "AddComponentMenu",
    "HelpURL",
    "Icon",
    "DrivenTransformProperties",
    "drives_transform",
    "DrivesTransform",
    # Core assets
    "Material",
    "PhysicMaterial",
    "PhysicMaterialRef",
    "Texture",
    "RenderTexture",
    "Mesh",
    "Shader",
    "AudioClip",
    "AnimationClip",
    "AnimationFrame",
    "AnimStateMachine",
    "AnimState",
    "AnimClipEntry",
    "AnimTransition",
    "AnimCondition",
    "AnimParameter",
    "AssetFile",
    "AssetManager",
    "SandboxPath",
    "TextureRef",
    "RenderTextureRef",
    "ShaderRef",
    "AudioClipRef",
    "AnimationClipRef",
    "AnimStateMachineRef",
    "RenderEffectRef",
    "DataAssetRef",
    # Debug — class only (use Debug.log / Debug.log_warning / …)
    "Debug",
    # Submodules
    "core",
    "components",
    "lifecycle",
    "physics",
    "rendergraph",
    "renderstack",
    "resources",
    "scene",
    "input",
    "ui",
    # Scene
    "GameObjectQuery",
    "LayerMask",
    "SceneManager",
    # Timing & math utilities
    "Time",
    "Mathf",
    # Coroutines
    "Coroutine",
    "WaitForSeconds",
    "WaitForSecondsRealtime",
    "WaitForEndOfFrame",
    "WaitForFrames",
    "WaitForFixedUpdate",
    "WaitUntil",
    "WaitWhile",
    # Batch processing & channels
    "batch_read",
    "batch_write",
    "create_batch_handle",
    "create_component_batch_handle",
    "Channel",
    "load",
    "store",
    "World",
    "WorldManager",
    "WorldSnapshot",
    "rl",
    # Object lifecycle
    "Instantiate",
    "Destroy",
]
