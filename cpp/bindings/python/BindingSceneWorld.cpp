#include "BindingSceneInternal.h"
#include "ComponentBindingRegistry.h"
#include "JsonPyBridge.h"
#include "PythonCallback.h"
#include "function/resources/InxMaterial/InxMaterial.h"
#include "function/scene/Camera.h"
#include "function/scene/ComponentFactory.h"
#include "function/scene/ComponentRecord.h"
#include "function/scene/GameObject.h"
#include "function/scene/MeshRenderer.h"
#include "function/scene/PyComponentProxy.h"
#include "function/scene/Rigidbody.h"
#include "function/scene/Scene.h"
#include "function/scene/SceneManager.h"
#include "function/scene/SkeletonInstance.h"
#include "function/scene/Transform.h"
#include "function/scene/WorldSnapshot.h"
#include "function/scene/physics/PhysicsWorld.h"
#include <algorithm>
#include <memory>
#include <optional>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace py = pybind11;

namespace infernux::scene_binding
{

namespace
{

template <typename Result, typename... Arguments>
std::function<Result(Arguments...)> BindFrameCallback(py::object value)
{
    if (value.is_none())
        return {};
    auto callback = std::make_shared<PythonCallback>(py::cast<py::function>(value));
    // An in-flight owner may retain the callback while Python replaces it.
    // Copies only retain the shared holder; enter Python once on invocation.
    return [callback = std::move(callback)](Arguments... arguments) -> Result {
        py::gil_scoped_acquire acquire;
        if constexpr (std::is_void_v<Result>)
            callback->function(arguments...);
        else
            return callback->function(arguments...).template cast<Result>();
    };
}

class PythonWorldScope final
{
  public:
    explicit PythonWorldScope(uint64_t id) : m_id(id)
    {
    }
    void Enter()
    {
        if (m_scope)
            throw std::logic_error("RuntimeWorld scope is already active");
        auto *world = SceneManager::Instance().FindRuntimeWorld(m_id);
        if (!world)
            throw std::logic_error("RuntimeWorld has retired");
        m_scope.emplace(world);
    }
    void Exit()
    {
        m_scope.reset();
    }

  private:
    uint64_t m_id;
    std::optional<WorldExecutionScope> m_scope;
};

enum class ResultTargetStatus
{
    Ready,
    Waiting,
    Stale,
    Changed
};

using RigidbodyEpoch = std::tuple<uint32_t, uint32_t, uint64_t, uint64_t>;
using ResultTargetEpoch = std::variant<std::monostate, uint64_t, RigidbodyEpoch>;

std::optional<ResultTargetEpoch> ReadResultTargetEpoch(const Component &component, const Rigidbody *body)
{
    if (body) {
        if (auto epoch = body->GetResultTargetEpoch())
            return *epoch;
        return std::nullopt;
    }
    if (const auto *mesh = dynamic_cast<const MeshRenderer *>(&component))
        return mesh->GetInlineMeshVersion();
    if (const auto *skeleton = dynamic_cast<const SkeletonInstance *>(&component)) {
        if (auto epoch = skeleton->GetResultTargetEpoch())
            return *epoch;
        return std::nullopt;
    }
    return std::monostate{};
}

class ResultTargetBatch
{
  public:
    explicit ResultTargetBatch(const std::vector<Component *> &components)
    {
        m_targets.reserve(components.size());
        for (const Component *component : components) {
            if (!component)
                throw std::invalid_argument("result target requires a native component");
            auto epoch = ReadResultTargetEpoch(*component, dynamic_cast<const Rigidbody *>(component));
            if (!epoch)
                throw std::invalid_argument("result target has no bound state");
            m_targets.push_back({component->GetHandle(), *epoch});
        }
    }

    py::tuple Handles() const
    {
        py::tuple handles(m_targets.size());
        for (size_t index = 0; index < m_targets.size(); ++index)
            handles[index] = py::cast(m_targets[index].handle, py::return_value_policy::copy);
        return handles;
    }

    py::tuple Inspect(const SceneManager &manager, bool requireBodyReady, bool collect) const
    {
        std::vector<Component *> resolved;
        if (collect)
            resolved.reserve(m_targets.size());
        bool waiting = false;
        uint64_t worldId = 0;
        Scene *world = nullptr;
        for (const auto &target : m_targets) {
            if (worldId != target.handle.worldId) {
                worldId = target.handle.worldId;
                world = manager.GetSceneByWorldId(worldId);
            }
            Component *component = world ? world->ResolveComponent(target.handle) : nullptr;
            if (!component || world->IsPendingDestroy(component->GetGameObject()))
                return py::make_tuple(ResultTargetStatus::Stale, py::tuple());

            const auto *body = dynamic_cast<const Rigidbody *>(component);
            if (!std::holds_alternative<std::monostate>(target.epoch) &&
                ReadResultTargetEpoch(*component, body) != target.epoch)
                return py::make_tuple(ResultTargetStatus::Changed, py::tuple());
            if (requireBodyReady && body &&
                !PhysicsWorld::Instance().IsBodyInBroadphase(body->GetParticipatingBodyId()))
                waiting = true;
            if (collect)
                resolved.push_back(component);
        }
        if (waiting)
            return py::make_tuple(ResultTargetStatus::Waiting, py::tuple());

        py::tuple targets(resolved.size());
        for (size_t index = 0; index < resolved.size(); ++index)
            targets[index] = ComponentBindingRegistry::Instance().CastToPython(resolved[index]);
        return py::make_tuple(ResultTargetStatus::Ready, targets);
    }

  private:
    struct Target
    {
        ObjectHandle handle;
        ResultTargetEpoch epoch;
    };

    std::vector<Target> m_targets;
};

} // namespace

static void ValidatePrefabNativeRecords(const nlohmann::json &node)
{
    ComponentFactory::ValidateDocument("Transform", node.at("transform"));
    std::vector<std::string> types{"Transform"};
    for (const auto &component : node.at("components")) {
        const auto record = DecodeComponentRecord(component);
        if (record.kind != ComponentRecordKind::Native)
            continue;
        const auto &type = record.nativeTypeName;
        ComponentFactory::ValidateDocument(type, BuildNativeComponentDocument(record));
        const auto blockers = ComponentFactory::GetAttachmentBlockers(type, types);
        if (!blockers.empty())
            throw std::invalid_argument(type + ": " + blockers.front());
        types.push_back(type);
    }
    for (size_t i = 1; i < types.size(); ++i) {
        for (const auto &required : ComponentFactory::GetTypeConstraints(types[i]).requiredTypes) {
            bool found = false;
            for (size_t j = 0; j < types.size() && !found; ++j) {
                if (j == i)
                    continue;
                const auto &type = types[j];
                const auto &aliases = ComponentFactory::GetTypeConstraints(type).satisfiedTypes;
                found = type == required || "native:infernux." + type == required ||
                        std::find(aliases.begin(), aliases.end(), required) != aliases.end();
            }
            if (!found)
                throw std::invalid_argument(types[i] + " requires missing component '" + required + "'");
        }
    }
    for (const auto &child : node.at("children"))
        ValidatePrefabNativeRecords(child);
}

py::dict ToPythonInstantiationIds(const InstantiationIds &ids)
{
    py::dict mapping;
    for (const auto &[source, published] : ids)
        mapping[py::int_(source)] = py::make_tuple(published.object, published.transform, published.components);
    return mapping;
}

static void BindSceneEnvironment(NativeClass<Scene> &cls)
{
    cls.def_property("name", &Scene::GetName, &Scene::SetName)
        .def_property_readonly("is_preview", &Scene::IsPreview)
        .def(
            "get_environment",
            [](const Scene &scene) {
                const SceneEnvironmentSettings &env = scene.GetEnvironment();
                py::dict d;
                d["skybox_material_guid"] = env.skyboxMaterialGuid;
                d["sky_top_color"] = py::make_tuple(env.skyTopColor.r, env.skyTopColor.g, env.skyTopColor.b);
                d["sky_horizon_color"] =
                    py::make_tuple(env.skyHorizonColor.r, env.skyHorizonColor.g, env.skyHorizonColor.b);
                d["sky_ground_color"] =
                    py::make_tuple(env.skyGroundColor.r, env.skyGroundColor.g, env.skyGroundColor.b);
                d["sky_exposure"] = env.skyExposure;
                d["sky_season"] = env.skySeason;
                d["ambient_source"] = env.ambientSource;
                d["ambient_intensity"] = env.ambientIntensity;
                d["ambient_color"] = py::make_tuple(env.ambientColor.r, env.ambientColor.g, env.ambientColor.b);
                d["ambient_sky_color"] =
                    py::make_tuple(env.ambientSkyColor.r, env.ambientSkyColor.g, env.ambientSkyColor.b);
                d["ambient_equator_color"] =
                    py::make_tuple(env.ambientEquatorColor.r, env.ambientEquatorColor.g, env.ambientEquatorColor.b);
                d["ambient_ground_color"] =
                    py::make_tuple(env.ambientGroundColor.r, env.ambientGroundColor.g, env.ambientGroundColor.b);
                return d;
            },
            "Get the scene environment (skybox material + ambient) settings as a dict")
        .def(
            "set_environment",
            [](Scene &scene, const py::dict &d) {
                SceneEnvironmentSettings env = scene.GetEnvironment();
                const auto readColor = [&](const char *key, glm::vec3 &out) {
                    if (!d.contains(key))
                        return;
                    py::sequence seq = d[key].cast<py::sequence>();
                    out = glm::vec3(seq[0].cast<float>(), seq[1].cast<float>(), seq[2].cast<float>());
                };
                if (d.contains("skybox_material_guid"))
                    env.skyboxMaterialGuid = d["skybox_material_guid"].cast<std::string>();
                readColor("sky_top_color", env.skyTopColor);
                readColor("sky_horizon_color", env.skyHorizonColor);
                readColor("sky_ground_color", env.skyGroundColor);
                if (d.contains("sky_exposure"))
                    env.skyExposure = glm::clamp(d["sky_exposure"].cast<float>(), 0.0f, 8.0f);
                if (d.contains("sky_season"))
                    env.skySeason = glm::clamp(d["sky_season"].cast<int>(), 0, 4);
                if (d.contains("ambient_source"))
                    env.ambientSource = glm::clamp(d["ambient_source"].cast<int>(), 0, 2);
                if (d.contains("ambient_intensity"))
                    env.ambientIntensity = glm::clamp(d["ambient_intensity"].cast<float>(), 0.0f, 8.0f);
                readColor("ambient_color", env.ambientColor);
                readColor("ambient_sky_color", env.ambientSkyColor);
                readColor("ambient_equator_color", env.ambientEquatorColor);
                readColor("ambient_ground_color", env.ambientGroundColor);
                scene.SetEnvironment(env);
            },
            py::arg("settings"),
            "Update scene environment settings from a dict (missing keys keep their current value)")
        .def(
            "resolve_skybox_material", [](const Scene &scene) { return scene.ResolveSkyboxMaterial(); },
            "Resolve the active skybox material (environment asset or builtin procedural sky)")
        .def("set_playing", &Scene::SetPlaying, py::arg("playing"), "Set the scene play-state flag");
}

static void BindSceneObjects(NativeClass<Scene> &cls)
{
    cls.def("create_game_object", &Scene::CreateGameObject, py::return_value_policy::reference,
            py::arg("name") = "GameObject", "Create a new empty GameObject in this scene")
        .def(
            "create_primitive",
            [](Scene *scene, PrimitiveType type, const std::string &name) {
                return CreatePrimitiveObject(scene, type, name);
            },
            py::return_value_policy::reference, py::arg("type"), py::arg("name") = "",
            "Create a primitive GameObject (Cube, Sphere, Capsule, Cylinder, Plane)")
        .def(
            "create_primitives_batch",
            [](Scene *scene, PrimitiveType type, size_t count, const std::string &namePrefix, bool withColliders) {
                return CreatePrimitiveObjectsBatch(scene, type, count, namePrefix, withColliders);
            },
            py::arg("type"), py::arg("count"), py::arg("name_prefix") = "", py::arg("with_colliders") = true,
            "Batch-create N primitive GameObjects. Returns a list of GameObjects.")
        .def(
            "create_from_model",
            [](Scene *scene, const std::string &guid, const std::string &name) {
                return CreateModelObject(scene, guid, name);
            },
            py::return_value_policy::reference, py::arg("guid"), py::arg("name") = "",
            "Create a GameObject from a mesh asset GUID")
        .def(
            "get_root_objects",
            [](Scene *scene) {
                std::vector<GameObject *> result;
                for (const auto &obj : scene->GetRootObjects()) {
                    result.push_back(obj.get());
                }
                return result;
            },
            py::return_value_policy::reference, "Get all root-level GameObjects")
        .def("get_all_objects", &Scene::GetAllObjects, py::return_value_policy::reference,
             "Get all GameObjects in the scene")
        .def("_get_roots_containing_prefab_instances", &Scene::GetRootsContainingPrefabInstances,
             py::return_value_policy::reference,
             "Get root GameObjects whose subtrees contain at least one linked prefab instance")
        .def("_get_py_component_objects", &Scene::GetPyComponentObjects, py::return_value_policy::reference,
             "Get GameObjects hosting one or more Python components")
        .def("_get_model_instance_guids", &Scene::GetModelInstanceGuids,
             "Get sorted unique compound model asset GUIDs referenced in this scene")
        .def("_get_model_instance_roots", &Scene::GetModelInstanceRoots, py::arg("guid"),
             py::return_value_policy::reference,
             "Get model container root GameObjects matching a persisted model source GUID")
        .def("_has_shadow_casting_lights", &Scene::HasActiveShadowCastingLights,
             "Check whether any active and enabled Light in this scene casts shadows")
        .def(
            "find_objects_with_component",
            [](Scene &scene, const std::string &typeName) {
                std::vector<GameObject *> result;
                const auto visit = [&](const auto &self, GameObject *object) -> void {
                    if (!object)
                        return;
                    for (const auto &component : object->GetAllComponents()) {
                        if (component && component->IsComponentType(typeName)) {
                            result.push_back(object);
                            break;
                        }
                    }
                    for (const auto &child : object->GetChildren())
                        self(self, child.get());
                };
                for (const auto &root : scene.GetRootObjects())
                    visit(visit, root.get());
                return result;
            },
            py::return_value_policy::reference, py::arg("type_name"),
            "Find GameObjects containing a native component type")
        .def("find", &Scene::Find, py::return_value_policy::reference, py::arg("name"), "Find a GameObject by name")
        .def("find_by_id", &Scene::FindByID, py::return_value_policy::reference, py::arg("id"),
             "Find a GameObject by ID")
        .def("resolve_game_object", &Scene::ResolveGameObject, py::return_value_policy::reference, py::arg("handle"),
             "Resolve a stable GameObject handle, or return None when stale")
        .def(
            "_resolve_native_component",
            [](Scene &scene, const ObjectHandle &handle, py::handle owner) -> Component * {
                Component *component = scene.ResolveComponent(handle);
                if (auto *proxy = dynamic_cast<PyComponentProxy *>(component);
                    proxy && !proxy->GetPyComponent().is(owner))
                    return nullptr;
                return component;
            },
            py::return_value_policy::reference, py::arg("handle"), py::arg("owner"))
        .def(
            "resolve_component",
            [](Scene &scene, const ObjectHandle &handle) -> py::object {
                Component *component = scene.ResolveComponent(handle);
                if (!component)
                    return py::none();
                return ComponentBindingRegistry::Instance().CastToPython(component);
            },
            py::arg("handle"), "Resolve a stable Component or Transform handle, or return None when stale")
        .def("find_object_by_id", &Scene::FindByID, py::return_value_policy::reference, py::arg("id"),
             "Alias for find_by_id. Find a GameObject by ID")
        .def("find_with_tag", &Scene::FindWithTag, py::return_value_policy::reference, py::arg("tag"),
             "Find the first GameObject with a given tag")
        .def("find_game_objects_with_tag", &Scene::FindGameObjectsWithTag, py::return_value_policy::reference,
             py::arg("tag"), "Find all GameObjects with a given tag")
        .def("find_game_objects_in_layer", &Scene::FindGameObjectsInLayer, py::return_value_policy::reference,
             py::arg("layer"), "Find all GameObjects in a given layer")
        .def("destroy_game_object", &Scene::DestroyGameObject, py::arg("game_object"),
             "Destroy a GameObject (will be removed at end of frame)")
        .def("is_pending_destroy", &Scene::IsPendingDestroy, py::arg("game_object"),
             "Check whether an object or one of its parents is queued for destruction or being destroyed")
        .def(
            "_remove_game_object_immediately",
            [](Scene &scene, GameObject *object) {
                if (!object || object->GetScene() != &scene)
                    throw std::invalid_argument("Immediate removal requires an object owned by this Scene");
                scene.RemoveGameObject(object);
            },
            py::arg("game_object"), "Remove one transaction-owned object without draining the Scene destroy queue")
        .def(
            "_clone_game_object",
            [](Scene &scene, GameObject *source, GameObject *parent, bool worldSpace,
               const std::optional<glm::vec3> &position, const std::optional<glm::quat> &rotation) {
                InstantiationIds ids;
                auto *root = scene.InstantiateGameObject(source, ids, parent, worldSpace, {position, rotation, {}, {}});
                return py::make_tuple(py::cast(root, py::return_value_policy::reference),
                                      ToPythonInstantiationIds(ids));
            },
            py::arg("source"), py::arg("parent") = nullptr, py::arg("instantiate_in_world_space") = false,
            py::arg("position") = py::none(), py::arg("rotation") = py::none(),
            "Internal native clone and source-to-published object/component identities")
        .def(
            "_clone_game_objects",
            [](Scene &scene, GameObject *source, const FloatArray &positions,
               const std::optional<FloatArray> &rotations, const std::optional<FloatArray> &scales, GameObject *parent,
               bool instantiateInWorldSpace, bool returnObjects, bool returnIds) {
                return InstantiateGameObjectsBatch(scene, source, positions, rotations, scales, parent,
                                                   instantiateInWorldSpace, returnObjects, returnIds);
            },
            py::arg("source"), py::arg("positions"), py::arg("rotations") = py::none(), py::arg("scales") = py::none(),
            py::arg("parent") = nullptr, py::arg("instantiate_in_world_space") = true, py::arg("return_objects") = true,
            py::arg("return_ids") = false, "Internal native bulk subtree clone used by the public Instantiate overload")
        .def(
            "_instantiate_document",
            [](Scene &scene, const PythonDocument &document, GameObject *parent) {
                InstantiationIds ids;
                auto *root = scene.InstantiateFromDocument(document.value, ids, parent);
                return py::make_tuple(py::cast(root, py::return_value_policy::reference),
                                      ToPythonInstantiationIds(ids));
            },
            py::return_value_policy::reference, py::arg("document"), py::arg("parent") = nullptr,
            "Internal native ObjectGraph instantiate; Python callers must preflight first")
        .def(
            "_instantiate_documents",
            [](Scene &scene, const std::vector<PythonDocument> &documents, const std::vector<GameObject *> &parents) {
                std::vector<nlohmann::json> nativeDocuments;
                nativeDocuments.reserve(documents.size());
                for (const auto &document : documents)
                    nativeDocuments.push_back(document.value);
                std::vector<InstantiationIds> ids;
                const auto roots = scene.InstantiateFromDocuments(nativeDocuments, parents, ids);
                py::list result;
                for (size_t index = 0; index < roots.size(); ++index)
                    result.append(py::make_tuple(py::cast(roots[index], py::return_value_policy::reference),
                                                 ToPythonInstantiationIds(ids[index])));
                return result;
            },
            py::arg("documents"), py::arg("parents"),
            "Internal preflighted ObjectGraph batch; all native roots attach before Awake")
        .def("process_pending_destroys", &Scene::ProcessPendingDestroys, "Process pending GameObject destroys")
        .def("is_playing", &Scene::IsPlaying, "Check if the scene is in play mode")
        .def("start", &Scene::Start, "Trigger Awake+Start on all components (idempotent — skipped if already started)")
        .def("awake_object", &Scene::AwakeObject, py::arg("game_object"),
             "Re-run Awake+OnEnable on a GameObject and its descendants (used after undo deserialization)");
}

static void BindSceneState(NativeClass<Scene> &cls)
{
    cls.def_property_readonly("physics_backend", &Scene::GetPhysicsBackend,
                              "Physics backend selected by the Scene asset")
        .def("_set_authoring_physics_backend", &Scene::SetPhysicsBackend, py::arg("backend"),
             "Apply the Scene Inspector document edit")
        .def_property_readonly("physics_backend_writable", &Scene::IsPhysicsBackendWritable)
        .def_property_readonly("structure_version", &Scene::GetStructureVersion,
                               "Monotonic counter bumped on structural changes (add/remove/reparent)")
        .def_property_readonly("_component_lifetime_version", &Scene::GetComponentLifetimeVersion,
                               "Monotonic counter bumped when components or objects retire or replace")
        .def_property_readonly("temporal_discontinuity_revision", &Scene::GetTemporalDiscontinuityRevision,
                               "Monotonic counter bumped only by explicit world-time jumps")
        .def_property_readonly("world_id", &Scene::GetWorldId, "Unique identity of this native Scene world")
        .def_property_readonly("_runtime_world_id",
                               [](const Scene &scene) {
                                   auto *world = scene.GetRuntimeWorld();
                                   return world ? world->id : 0;
                               })
        // Camera management
        .def_property("main_camera", &Scene::GetMainCamera, &Scene::SetMainCamera, py::return_value_policy::reference,
                      "Get/set the explicitly preferred Camera component for this scene")
        .def_property_readonly(
            "effective_game_camera", [](Scene &scene) { return scene.FindGameCamera(nullptr); },
            py::return_value_policy::reference,
            "Get the explicitly preferred active Camera, or the first active camera by depth")
        .def_property_readonly(
            "active_game_cameras", [](Scene &scene) { return scene.GetActiveGameCameras(nullptr); },
            py::return_value_policy::reference, "Get all active Game cameras in stable depth order");
}

struct FastCppPropKeys
{
    PyObject *cppComponent = PyUnicode_InternFromString("_cpp_component");
    PyObject *isDestroyed = PyUnicode_InternFromString("_is_destroyed");
    PyObject *cleanupBinding = PyUnicode_InternFromString("_native_cleanup_binding");
    PyObject *nativeScene = PyUnicode_InternFromString("_native_scene");
    PyObject *boundVersion = PyUnicode_InternFromString("_bound_structure_version");
    PyObject *missSentinel = PyBaseObject_Type.tp_alloc(&PyBaseObject_Type, 0);

    ~FastCppPropKeys()
    {
        Py_XDECREF(cppComponent);
        Py_XDECREF(isDestroyed);
        Py_XDECREF(cleanupBinding);
        Py_XDECREF(nativeScene);
        Py_XDECREF(boundVersion);
        Py_XDECREF(missSentinel);
    }
};

static PyObject *ResolveLiveFastCppComponent(const FastCppPropKeys &keys, PyObject *instance, PyObject *expectedType)
{
    PyObject **dictPtr = _PyObject_GetDictPtr(instance);
    if (!dictPtr || !*dictPtr || !PyDict_CheckExact(*dictPtr))
        return nullptr;
    PyObject *dict = *dictPtr;
    PyObject *cpp = PyDict_GetItem(dict, keys.cppComponent);
    if (!cpp || reinterpret_cast<PyObject *>(Py_TYPE(cpp)) != expectedType)
        return nullptr;
    PyObject *destroyed = PyDict_GetItem(dict, keys.isDestroyed);
    if (destroyed && destroyed != Py_False) {
        if (destroyed == Py_True)
            return nullptr;
        const int truthy = PyObject_IsTrue(destroyed);
        if (truthy < 0)
            PyErr_Clear();
        if (truthy != 0)
            return nullptr;
    }
    if (PyDict_GetItem(dict, keys.cleanupBinding) != nullptr)
        return nullptr;
    PyObject *sceneObj = PyDict_GetItem(dict, keys.nativeScene);
    PyObject *boundObj = PyDict_GetItem(dict, keys.boundVersion);
    if (!sceneObj || !boundObj || !PyLong_CheckExact(boundObj))
        return nullptr;
    int overflow = 0;
    const long long boundRev = PyLong_AsLongLongAndOverflow(boundObj, &overflow);
    if (overflow != 0 || boundRev < 0)
        return nullptr;
    try {
        py::detail::type_caster<Scene> sceneCaster;
        if (!sceneCaster.load(py::handle(sceneObj), false))
            return nullptr;
        if (static_cast<Scene &>(sceneCaster).GetComponentLifetimeVersion() != static_cast<uint64_t>(boundRev))
            return nullptr;
    } catch (const std::runtime_error &) {
        return nullptr;
    }
    return cpp;
}

static PyObject *FastCppPropertyGet(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "_fast_cpp_prop_get expects 3 arguments");
        return nullptr;
    }
    const auto &keys = *static_cast<const FastCppPropKeys *>(PyCapsule_GetPointer(self, nullptr));
    PyObject *cpp = ResolveLiveFastCppComponent(keys, args[0], args[1]);
    if (!cpp)
        return Py_NewRef(keys.missSentinel);
    PyObject *res = PyObject_CallOneArg(args[2], cpp);
    if (res)
        return res;
    if (PyErr_ExceptionMatches(PyExc_RuntimeError)) {
        PyErr_Clear();
        return Py_NewRef(keys.missSentinel);
    }
    return nullptr;
}

static PyObject *FastCppPropertySet(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "_fast_cpp_prop_set expects 4 arguments");
        return nullptr;
    }
    const auto &keys = *static_cast<const FastCppPropKeys *>(PyCapsule_GetPointer(self, nullptr));
    PyObject *cpp = ResolveLiveFastCppComponent(keys, args[0], args[1]);
    if (!cpp)
        return Py_NewRef(Py_False);
    PyObject *callArgs[2] = {cpp, args[3]};
    PyObject *res = PyObject_Vectorcall(args[2], callArgs, 2, nullptr);
    if (res) {
        Py_DECREF(res);
        return Py_NewRef(Py_True);
    }
    if (PyErr_ExceptionMatches(PyExc_RuntimeError)) {
        PyErr_Clear();
        return Py_NewRef(Py_False);
    }
    return nullptr;
}

static PyMethodDef kFastCppPropGetDef = {"_fast_cpp_prop_get", reinterpret_cast<PyCFunction>(FastCppPropertyGet),
                                         METH_FASTCALL, nullptr};
static PyMethodDef kFastCppPropSetDef = {"_fast_cpp_prop_set", reinterpret_cast<PyCFunction>(FastCppPropertySet),
                                         METH_FASTCALL, nullptr};

void BindScene(py::module_ &m)
{
    py::enum_<PhysicsBackend>(m, "PhysicsBackend").value("CPU", PhysicsBackend::CPU).value("GPU", PhysicsBackend::GPU);
    NativeClass<Scene> cls(m, "Scene");
    BindSceneEnvironment(cls);
    BindSceneObjects(cls);
    BindSceneDocuments(cls);
    BindSceneState(cls);

    auto *keys = new FastCppPropKeys();
    py::capsule keysCap(keys, [](void *p) { delete static_cast<FastCppPropKeys *>(p); });
    m.attr("_fast_cpp_prop_miss") = py::reinterpret_borrow<py::object>(keys->missSentinel);
    m.attr("_fast_cpp_prop_get") =
        py::reinterpret_steal<py::object>(PyCFunction_NewEx(&kFastCppPropGetDef, keysCap.ptr(), m.ptr()));
    m.attr("_fast_cpp_prop_set") =
        py::reinterpret_steal<py::object>(PyCFunction_NewEx(&kFastCppPropSetDef, keysCap.ptr(), m.ptr()));
}

void BindSceneManager(py::module_ &m)
{
    py::class_<RuntimeWorldHandle, std::shared_ptr<RuntimeWorldHandle>>(m, "_RuntimeWorldHandle")
        .def_readonly("id", &RuntimeWorldHandle::id)
        .def_readonly("management_session", &RuntimeWorldHandle::managementSession)
        .def_readonly("state", &RuntimeWorldHandle::state)
        .def_readwrite("error", &RuntimeWorldHandle::error)
        .def_readwrite("retirement_outcome", &RuntimeWorldHandle::retirementOutcome)
        .def_readwrite("display_in_game", &RuntimeWorldHandle::displayInGame)
        .def_readonly("pending_primary", &RuntimeWorldHandle::pendingPrimary)
        .def_readwrite("destroy_requested", &RuntimeWorldHandle::destroyRequested);
    py::enum_<SceneManager::RuntimeFrameBarrier>(m, "NativeRuntimeFrameBarrier")
        .value("FIXED_SCRIPT", SceneManager::RuntimeFrameBarrier::FixedScript)
        .value("PHYSICS_POST_SCRIPT", SceneManager::RuntimeFrameBarrier::PhysicsPostScript)
        .value("TRANSFORM_TO_PHYSICS", SceneManager::RuntimeFrameBarrier::TransformToPhysics)
        .value("PHYSICS_SIMULATION", SceneManager::RuntimeFrameBarrier::PhysicsSimulation)
        .value("PHYSICS_TO_TRANSFORM", SceneManager::RuntimeFrameBarrier::PhysicsToTransform)
        .value("TRANSFORM_RESOLVE", SceneManager::RuntimeFrameBarrier::TransformResolve)
        .value("FINAL_TRANSFORM_RESOLVE", SceneManager::RuntimeFrameBarrier::FinalTransformResolve)
        .value("ANIMATION_EVALUATION", SceneManager::RuntimeFrameBarrier::AnimationEvaluation)
        .value("ANIMATION_TIMELINE", SceneManager::RuntimeFrameBarrier::AnimationTimeline)
        .value("RENDER_EXTRACTION", SceneManager::RuntimeFrameBarrier::RenderExtraction)
        .value("RENDER_GRAPH", SceneManager::RuntimeFrameBarrier::RenderGraph)
        .value("SNAPSHOT_PUBLICATION", SceneManager::RuntimeFrameBarrier::SnapshotPublication)
        .value("RENDER_SUBMITTED", SceneManager::RuntimeFrameBarrier::RenderSubmitted)
        .value("RENDER_PRESENTED", SceneManager::RuntimeFrameBarrier::RenderPresented)
        .value("PENDING_DESTROY", SceneManager::RuntimeFrameBarrier::PendingDestroy)
        .value("UPDATE_SCRIPT", SceneManager::RuntimeFrameBarrier::UpdateScript)
        .value("LATE_SCRIPT", SceneManager::RuntimeFrameBarrier::LateScript);

    py::class_<PythonWorldScope>(m, "_RuntimeWorldScope")
        .def(py::init<uint64_t>())
        .def("__enter__", &PythonWorldScope::Enter)
        .def("__exit__", [](PythonWorldScope &scope, py::object, py::object, py::object) { scope.Exit(); });
    py::class_<RuntimeWorld::FrameTime>(m, "_FrameTime")
        .def_readonly("time", &RuntimeWorld::FrameTime::time)
        .def_readonly("unscaled_time", &RuntimeWorld::FrameTime::unscaledTime)
        .def_readonly("delta_time", &RuntimeWorld::FrameTime::deltaTime)
        .def_readonly("unscaled_delta_time", &RuntimeWorld::FrameTime::unscaledDeltaTime)
        .def_readonly("smooth_delta_time", &RuntimeWorld::FrameTime::smoothDeltaTime)
        .def_readonly("frame_count", &RuntimeWorld::FrameTime::frameCount);

    py::class_<SceneManager::RuntimeStepGroup>(m, "_RuntimeStepGroup")
        .def("__bool__", [](const SceneManager::RuntimeStepGroup &group) { return !group.members.empty(); });
    py::enum_<SceneManager::RuntimeStepStatus>(m, "_RuntimeStepStatus")
        .value("Pending", SceneManager::RuntimeStepStatus::Pending)
        .value("Completed", SceneManager::RuntimeStepStatus::Completed)
        .value("Cancelled", SceneManager::RuntimeStepStatus::Cancelled);

    py::class_<WorldSnapshot, std::shared_ptr<WorldSnapshot>>(m, "_WorldSnapshot")
        .def_readonly("source_world_id", &WorldSnapshot::sourceWorldId)
        .def_property_readonly("uses_gpu_physics", [](const WorldSnapshot &s) { return s.usesGpuPhysics != 0; })
        .def_property_readonly("transform_count", [](const WorldSnapshot &s) { return s.transforms.size(); })
        .def_property_readonly("rigidbody_count", [](const WorldSnapshot &s) { return s.rigidbodies.size(); })
        .def_property_readonly("jolt_byte_size", [](const WorldSnapshot &s) { return s.joltStateBytes.size(); })
        .def_property(
            "_python_state_bytes",
            [](const WorldSnapshot &s) {
                return py::bytes(reinterpret_cast<const char *>(s.pythonStateBytes.data()),
                                 static_cast<py::ssize_t>(s.pythonStateBytes.size()));
            },
            [](WorldSnapshot &s, py::bytes raw) {
                const std::string buf = raw;
                s.pythonStateBytes.assign(reinterpret_cast<const uint8_t *>(buf.data()),
                                          reinterpret_cast<const uint8_t *>(buf.data()) + buf.size());
            })
        .def("to_bytes",
             [](const WorldSnapshot &s) {
                 const auto bytes = s.ToBytes();
                 return py::bytes(reinterpret_cast<const char *>(bytes.data()), static_cast<py::ssize_t>(bytes.size()));
             })
        .def_static("from_bytes", [](py::bytes raw) {
            const std::string buf = raw;
            return std::make_shared<WorldSnapshot>(
                WorldSnapshot::FromBytes(reinterpret_cast<const uint8_t *>(buf.data()), buf.size()));
        });

    py::class_<SceneManager, std::unique_ptr<SceneManager, py::nodelete>>(m, "SceneManager")
        .def_static("instance", &SceneManager::Instance, py::return_value_policy::reference,
                    "Get the singleton SceneManager instance")
        .def_property_readonly("_frame_time", &SceneManager::GetFrameTime, py::return_value_policy::reference_internal)
        .def("get_realtime_since_startup", &SceneManager::GetRealtimeSinceStartup,
             "Monotonic real seconds since the owning engine started")
        .def_property_readonly("_current_runtime_world_id", &SceneManager::GetCurrentRuntimeWorldId)
        .def_property_readonly("_authoring_runtime_world_id",
                               [](const SceneManager &manager) { return manager.AuthoringWorld().id; })
        .def_property_readonly("_runtime_world_ids", &SceneManager::GetRuntimeWorldIds)
        .def_property_readonly("_published_runtime_world_handles", &SceneManager::GetPublishedRuntimeWorldHandles)
        .def_property_readonly("_primary_runtime_world_handle",
                               [](const SceneManager &manager) {
                                   const auto *world = manager.GetPrimaryRuntimeWorld();
                                   return world ? world->handle : nullptr;
                               })
        .def("_set_runtime_world_retirement_callbacks", &SceneManager::SetRuntimeWorldRetirementCallbacks)
        .def("_ensure_authoring_world", &SceneManager::EnsureAuthoringWorld)
        .def("_collect_retired_runtime_worlds", &SceneManager::CollectRetiredRuntimeWorlds)
        .def("_begin_runtime_world", [](SceneManager &manager) { return manager.BeginRuntimeWorld().id; })
        .def("_reserve_runtime_world", &SceneManager::ReserveRuntimeWorld)
        .def("_begin_runtime_world_management_session", &SceneManager::BeginRuntimeWorldManagementSession)
        .def("_end_runtime_world_management_session", &SceneManager::EndRuntimeWorldManagementSession)
        .def_property_readonly("_runtime_world_management_active", &SceneManager::IsRuntimeWorldManagementActive)
        .def("_begin_reserved_runtime_world",
             [](SceneManager &manager, const std::shared_ptr<RuntimeWorldHandle> &handle) {
                 return manager.BeginReservedRuntimeWorld(handle).id;
             })
        .def("_get_runtime_world_handle", &SceneManager::GetRuntimeWorldHandle)
        .def_property_readonly("_managed_runtime_world_handles", &SceneManager::GetManagedRuntimeWorldHandles)
        .def("_cancel_reserved_runtime_world", &SceneManager::CancelReservedRuntimeWorld)
        .def("_request_runtime_world_primary", &SceneManager::RequestRuntimeWorldPrimary)
        .def("_create_preparing_persistent_scene", &SceneManager::CreatePreparingPersistentScene)
        .def("_remap_preparing_world_references", &SceneManager::RemapPreparingWorldReferences)
        .def("_publish_runtime_world", &SceneManager::PublishRuntimeWorld)
        .def("_begin_runtime_world_retirement", &SceneManager::BeginRuntimeWorldRetirement)
        .def("_retire_runtime_world_scenes", &SceneManager::RetireRuntimeWorldScenes)
        .def("_finish_runtime_world_retirement", &SceneManager::FinishRuntimeWorldRetirement)
        .def("_set_primary_runtime_world", &SceneManager::SetPrimaryRuntimeWorld)
        .def("create_scene", &SceneManager::CreateScene, py::return_value_policy::reference, py::arg("name"),
             "Create a new empty scene")
        .def("_create_preview_scene", &SceneManager::CreatePreviewScene, py::return_value_policy::reference,
             py::arg("name"))
        .def("_close_preview_scene", &SceneManager::ClosePreviewScene, py::arg("scene"))
        .def("_get_preview_scenes",
             [](SceneManager &manager) {
                 py::list result;
                 for (const auto &scene : manager.GetPreviewScenes())
                     result.append(py::cast(scene.get(), py::return_value_policy::reference));
                 return result;
             })
        .def("unload_scene", &SceneManager::UnloadScene, py::arg("scene"),
             "Unload and destroy a scene, removing all its GameObjects and physics bodies")
        .def("get_active_scene", &SceneManager::GetActiveScene, py::return_value_policy::reference,
             "Get the currently active scene")
        .def("get_runtime_persistent_scene", &SceneManager::GetRuntimePersistentScene,
             py::return_value_policy::reference, "Get the runtime-only DontDestroyOnLoad Scene, or None")
        .def("find_runtime_object_by_id", &SceneManager::FindRuntimeObjectByID, py::return_value_policy::reference,
             py::arg("id"), "Find an object in the active or DontDestroyOnLoad runtime Scene")
        .def("set_active_scene", &SceneManager::SetActiveScene, py::arg("scene"), "Set the active scene")
        .def("prepare_active_scene_replacement", &SceneManager::PrepareActiveSceneReplacement,
             "Move queued DontDestroyOnLoad roots before replacing the active Scene document")
        .def("mark_temporal_discontinuity", &SceneManager::MarkActiveSceneTemporalDiscontinuity,
             "Mark an explicit time jump in the active scene for temporal render effects")
        .def("get_scene", &SceneManager::GetScene, py::return_value_policy::reference, py::arg("name"),
             "Get a scene by name")
        .def("get_scene_by_world_id", &SceneManager::GetSceneByWorldId, py::return_value_policy::reference,
             py::arg("world_id"), "Get a loaded scene by its stable runtime World identity")
        .def("get_scene_at", &SceneManager::GetSceneAt, py::return_value_policy::reference, py::arg("index"),
             "Get a loaded scene by its stable loaded-list index, or None")
        .def("move_scene_adjacent", &SceneManager::MoveSceneAdjacent, py::arg("dragged_world_id"),
             py::arg("target_world_id"), py::arg("after"), "Move a loaded scene before or after another loaded scene")
        .def("find_runtime_object", &SceneManager::FindRuntimeObject, py::return_value_policy::reference,
             py::arg("name"), "Find the first named GameObject across loaded scenes")
        .def("find_runtime_object_with_tag", &SceneManager::FindRuntimeObjectWithTag,
             py::return_value_policy::reference, py::arg("tag"),
             "Find the first tagged GameObject across loaded scenes")
        .def("find_runtime_objects_with_tag", &SceneManager::FindRuntimeObjectsWithTag,
             py::return_value_policy::reference, py::arg("tag"), "Find all tagged GameObjects across loaded scenes")
        .def("find_runtime_objects_in_layer", &SceneManager::FindRuntimeObjectsInLayer,
             py::return_value_policy::reference, py::arg("layer"),
             "Find all GameObjects in a layer across loaded scenes")
        .def("move_game_object_to_scene", &SceneManager::MoveGameObjectToScene, py::arg("game_object"),
             py::arg("destination"), "Move a root GameObject hierarchy to another loaded Scene")
        .def_property_readonly("scene_count", &SceneManager::GetSceneCount, "Number of currently loaded scenes")
        .def("is_playing", &SceneManager::IsPlaying, "Check if in play mode")
        .def(
            "set_runtime_input_callback",
            [](SceneManager &manager, py::object callback) {
                manager.SetRuntimeInputCallback(BindFrameCallback<void>(std::move(callback)));
            },
            py::arg("callback"))
        .def("_can_continue_runtime_frame", &SceneManager::CanContinueRuntimeFrame)
        .def("_simulation_state",
             [](const SceneManager &manager) {
                 const auto [epoch, playing, paused, generation, hasWorld] = manager.GetSimulationState();
                 (void)hasWorld;
                 return py::make_tuple(epoch, playing, paused, generation, manager.GetCurrentRuntimeWorldId());
             })
        .def("_check_runtime_phase_guard",
             [](const SceneManager &manager, uint64_t expectedEpoch, bool expectedPlaying, bool expectedPaused,
                uint64_t expectedGeneration, uint64_t expectedWorldId) -> int {
                 const auto [epoch, playing, paused, generation, hasWorld] = manager.GetSimulationState();
                 (void)hasWorld;
                 if (epoch != expectedEpoch || playing != expectedPlaying || paused != expectedPaused ||
                     generation != expectedGeneration || manager.GetCurrentRuntimeWorldId() != expectedWorldId) {
                     return 1;
                 }
                 return manager.CanContinueRuntimeFrame() ? 0 : 2;
             })
        .def("_make_fast_phase_guard",
             [](const SceneManager &manager, uint64_t expectedEpoch, bool expectedPlaying, bool expectedPaused,
                uint64_t expectedGeneration, uint64_t expectedWorldId) -> py::object {
                 struct FastGuardState
                 {
                     const SceneManager *mgr;
                     uint64_t epoch;
                     uint64_t gen;
                     uint64_t worldId;
                     bool playing;
                     bool paused;
                 };
                 auto *state = new FastGuardState{&manager,        expectedEpoch,   expectedGeneration,
                                                  expectedWorldId, expectedPlaying, expectedPaused};
                 py::capsule cap(state, "inx_fast_phase_guard",
                                 [](void *p) { delete static_cast<FastGuardState *>(p); });
                 static PyMethodDef s_methodDef = {
                     "_fast_phase_guard_call",
                     [](PyObject *self, PyObject *) -> PyObject * {
                         const auto *st =
                             static_cast<const FastGuardState *>(PyCapsule_GetPointer(self, "inx_fast_phase_guard"));
                         if (!st)
                             return nullptr;
                         const auto [ep, pl, pa, gn, hw] = st->mgr->GetSimulationState();
                         (void)hw;
                         if (ep != st->epoch || pl != st->playing || pa != st->paused || gn != st->gen ||
                             st->mgr->GetCurrentRuntimeWorldId() != st->worldId) {
                             return PyLong_FromLong(1);
                         }
                         return PyLong_FromLong(st->mgr->CanContinueRuntimeFrame() ? 0 : 2);
                     },
                     METH_NOARGS,
                     "Zero-arg C-API phase guard check",
                 };
                 return py::reinterpret_steal<py::object>(PyCFunction_NewEx(&s_methodDef, cap.ptr(), nullptr));
             })
        .def("_make_loop_phase_guard",
             [](const SceneManager &manager, uint64_t expectedEpoch, bool expectedPlaying, bool expectedPaused,
                uint64_t expectedGeneration, uint64_t expectedWorldId) -> py::object {
                 struct LoopGuardState
                 {
                     const SceneManager *mgr;
                     uint64_t epoch;
                     uint64_t gen;
                     uint64_t worldId;
                     bool playing;
                     bool paused;
                 };
                 auto *state = new LoopGuardState{&manager,        expectedEpoch,   expectedGeneration,
                                                  expectedWorldId, expectedPlaying, expectedPaused};
                 py::capsule cap(state, "inx_loop_phase_guard",
                                 [](void *p) { delete static_cast<LoopGuardState *>(p); });
                 static PyMethodDef s_loopDef = {
                     "_loop_phase_guard_call",
                     [](PyObject *self, PyObject *) -> PyObject * {
                         const auto *st =
                             static_cast<const LoopGuardState *>(PyCapsule_GetPointer(self, "inx_loop_phase_guard"));
                         if (!st)
                             return nullptr;
                         const auto [ep, pl, pa, gn, hw] = st->mgr->GetSimulationState();
                         (void)hw;
                         if (ep != st->epoch || pl != st->playing || pa != st->paused || gn != st->gen ||
                             st->mgr->GetCurrentRuntimeWorldId() != st->worldId ||
                             !st->mgr->CanContinueRuntimeFrame()) {
                             Py_INCREF(Py_True);
                             return Py_True;
                         }
                         Py_INCREF(Py_None);
                         return Py_None;
                     },
                     METH_NOARGS,
                     "Zero-alloc C-API loop guard returning None while valid, True on stop",
                 };
                 return py::reinterpret_steal<py::object>(PyCFunction_NewEx(&s_loopDef, cap.ptr(), nullptr));
             })
        .def(
            "_save_world_snapshot",
            [](SceneManager &manager, uint64_t worldId) {
                py::gil_scoped_release release;
                return std::make_shared<WorldSnapshot>(manager.SaveWorldSnapshot(worldId));
            },
            py::arg("world_id") = 0u)
        .def(
            "_restore_world_snapshot",
            [](SceneManager &manager, uint64_t worldId, const WorldSnapshot &snapshot) {
                py::gil_scoped_release release;
                manager.RestoreWorldSnapshot(worldId, snapshot);
            },
            py::arg("world_id"), py::arg("snapshot"))
        .def(
            "_reset_worlds_masked",
            [](SceneManager &manager, const std::vector<uint64_t> &worldIds,
               const py::array_t<uint8_t, py::array::c_style | py::array::forcecast> &mask,
               const std::vector<std::shared_ptr<WorldSnapshot>> &snapshots) {
                std::vector<uint8_t> maskVec(static_cast<size_t>(mask.size()));
                if (!maskVec.empty())
                    std::memcpy(maskVec.data(), mask.data(), maskVec.size());
                std::vector<const WorldSnapshot *> snapPtrs;
                snapPtrs.reserve(snapshots.size());
                for (const auto &sp : snapshots)
                    snapPtrs.push_back(sp.get());
                py::gil_scoped_release release;
                return manager.ResetWorldsMasked(worldIds, maskVec, snapPtrs);
            },
            py::arg("world_ids"), py::arg("mask"), py::arg("snapshots"))
        .def(
            "_reset_worlds_gpu_masked",
            [](SceneManager &manager, const std::vector<uint64_t> &worldIds,
               const std::shared_ptr<rhi::ComputeBuffer> &maskBuffer, uint64_t maskByteOffset, uint32_t maskMode,
               const std::vector<std::shared_ptr<WorldSnapshot>> &snapshots) {
                std::vector<const WorldSnapshot *> snapPtrs;
                snapPtrs.reserve(snapshots.size());
                for (const auto &sp : snapshots)
                    snapPtrs.push_back(sp.get());
                py::gil_scoped_release release;
                return manager.ResetWorldsGpuPhysicsMasked(worldIds, maskBuffer, maskByteOffset, maskMode, snapPtrs);
            },
            py::arg("world_ids"), py::arg("mask_buffer"), py::arg("mask_byte_offset"), py::arg("mask_mode"),
            py::arg("snapshots"))
        .def(
            "_step_worlds_parallel",
            [](SceneManager &manager, const std::vector<uint64_t> &worldIds, float deltaTime, bool runFixedUpdate) {
                py::gil_scoped_release release;
                return manager.StepWorldsParallel(worldIds, deltaTime, runFixedUpdate);
            },
            py::arg("world_ids"), py::arg("delta_time"), py::arg("run_fixed_update") = true)
        .def("_report_runtime_frame_progress", &SceneManager::ReportRuntimeFrameProgress)
        .def_property_readonly("_runtime_frame_generation",
                               [](const SceneManager &manager) { return std::get<3>(manager.GetSimulationState()); })
        .def(
            "set_runtime_lifecycle_callbacks",
            [](SceneManager &manager, py::object begin, py::object fixed, py::object update, py::object late,
               py::object editor, py::object end) {
                manager.SetRuntimeLifecycleCallbacks(
                    BindFrameCallback<void>(std::move(begin)), BindFrameCallback<void, float>(std::move(fixed)),
                    BindFrameCallback<void, float>(std::move(update)), BindFrameCallback<void, float>(std::move(late)),
                    BindFrameCallback<void, float>(std::move(editor)), BindFrameCallback<void>(std::move(end)));
            },
            py::arg("begin_frame"), py::arg("fixed_update"), py::arg("update"), py::arg("late_update"),
            py::arg("editor_update"), py::arg("end_frame"), "Install the shared Editor/Player runtime lifecycle bridge")
        .def(
            "set_runtime_frame_barrier_callback",
            [](SceneManager &manager, py::object callback, bool trackedWorldWork) {
                manager.SetRuntimeFrameBarrierCallback(
                    BindFrameCallback<void, SceneManager::RuntimeFrameBarrier>(std::move(callback)), trackedWorldWork);
            },
            py::arg("callback"), py::arg("tracked_world_work") = false,
            "Install the native runtime frame barrier bridge")
        .def("_retain_runtime_transform_consumer",
             [](SceneManager &manager, uint64_t worldId) {
                 using Consumer = std::shared_ptr<const void>;
                 auto consumer = std::make_unique<Consumer>(manager.RetainRuntimeTransformConsumer(worldId));
                 py::capsule owner(consumer.get(), [](void *value) { delete static_cast<Consumer *>(value); });
                 consumer.release();
                 return owner;
             })
        .def(
            "set_runtime_result_consumer_callback",
            [](SceneManager &manager, py::object callback, bool trackedWorldWork) {
                manager.SetRuntimeResultConsumerCallback(
                    BindFrameCallback<bool, SceneManager::RuntimeFrameBarrier>(std::move(callback)), trackedWorldWork);
            },
            py::arg("callback"), py::arg("tracked_world_work") = false)
        .def("_set_result_consumers_present", &SceneManager::SetRuntimeResultConsumersPresent)
        .def("_set_runtime_physics_preparation_pending", &SceneManager::SetRuntimePhysicsPreparationPending)
        .def("set_runtime_lifecycle_plan", &SceneManager::SetRuntimeLifecyclePlan, py::arg("revision"),
             py::arg("fixed_update_count"), py::arg("update_count"), py::arg("animation_update_count"),
             py::arg("late_update_count"),
             "Publish the immutable Python lifecycle phase plan to the native frame driver")
        .def("set_runtime_lifecycle_work_available", &SceneManager::SetRuntimeLifecycleWorkAvailable,
             py::arg("available"), "Enable lifecycle bridge calls only while Python components exist")
        .def("clear_runtime_lifecycle_callbacks", &SceneManager::ClearRuntimeLifecycleCallbacks,
             "Remove the shared runtime lifecycle bridge")
        .def("play", &SceneManager::Play, "Enter play mode")
        .def("_start_active_scene_for_play", &SceneManager::StartActiveSceneForPlay,
             py::arg("present_before_update") = false,
             "Internal: publish a transactionally loaded Scene into the current play session")
        .def("_start_scene_for_play", &SceneManager::StartSceneForPlay, py::arg("scene"),
             "Internal: publish one newly loaded additive Scene without resetting World time")
        .def("stop", &SceneManager::Stop, "Stop play mode")
        .def("pause", &SceneManager::Pause, "Pause play mode")
        .def("is_paused", &SceneManager::IsPaused, "Check if paused")
        .def("is_stepping", &SceneManager::IsStepping, "Check if an explicit paused simulation step is in progress")
        .def("_is_executing_step", &SceneManager::IsExecutingStep,
             "Internal lifecycle permission during native Step dispatch")
        .def("_retain_step_frame", &SceneManager::RetainStepFrame)
        .def_property_readonly("_step_permission_index", &SceneManager::GetStepPermissionIndex)
        .def_property_readonly("runtime_frame_count", &SceneManager::GetRuntimeFrameCount,
                               "Completed gameplay frames for the current active runtime scene")
        .def_property_readonly("simulation_epoch", &SceneManager::GetSimulationEpoch,
                               "Native simulation session identity; Fresh Play and Stop advance it")
        .def_property_readonly("fixed_step_index", &SceneManager::GetFixedStepIndex,
                               "Fixed bundles begun in this session, including empty-body and paused steps")
        .def_property_readonly("completed_fixed_step_index", &SceneManager::GetCompletedFixedStepIndex,
                               "Last completed physical integration in this Play session")
        .def_property_readonly("published_fixed_step_index", &SceneManager::GetPublishedFixedStepIndex)
        .def_property_readonly("fixed_step_pending", &SceneManager::HasPendingFixedStep)
        .def("get_fixed_time_step", &SceneManager::GetFixedTimeStep, "Get the fixed physics timestep in seconds")
        .def("set_fixed_time_step", &SceneManager::SetFixedTimeStep, py::arg("value"),
             "Set the fixed physics timestep in seconds")
        .def("get_frame_delta_time", &SceneManager::GetFrameDeltaTime)
        .def("get_max_fixed_delta_time", &SceneManager::GetMaxFixedDeltaTime,
             "Get the max clamped frame delta used by the fixed-step accumulator")
        .def("set_max_fixed_delta_time", &SceneManager::SetMaxFixedDeltaTime, py::arg("value"),
             "Set the max clamped frame delta used by the fixed-step accumulator")
        .def_property("time_scale", &SceneManager::GetTimeScale, &SceneManager::SetTimeScale,
                      "Global scale applied to gameplay and fixed-step simulation")
        .def_property_readonly("fixed_time", &SceneManager::GetFixedTime,
                               "Scaled simulation time at the current fixed step")
        .def_property_readonly("fixed_unscaled_time", &SceneManager::GetFixedUnscaledTime,
                               "Real time represented by completed fixed steps")
        .def("step", &SceneManager::Step, py::arg("delta_time") = 0.016f,
             "Queue one new logical frame for the paused target group. Existing admitted frames drain first; "
             "normal scaled accumulation determines zero or more unchanged fixed bundles.")
        .def("_request_paused_runtime_step", &SceneManager::RequestPausedRuntimeStep, py::arg("delta"))
        .def("_observe_paused_runtime_step", &SceneManager::ObservePausedRuntimeStep, py::arg("group"))
        .def("get_last_collider_sync_candidate_count", &SceneManager::GetLastColliderSyncCandidateCount,
             "Number of dirty collider handles considered by the most recent simulation frame")
        .def("get_last_rigidbody_sync_candidate_count", &SceneManager::GetLastRigidbodySyncCandidateCount,
             "Number of published body poses consumed by CPU Transforms in the most recent host frame")
        .def("get_last_interpolation_candidate_count", &SceneManager::GetLastInterpolationCandidateCount,
             "Number of CPU body poses processed for presentation interpolation in the most recent host frame")
        .def("get_global_transform_serial", &SceneManager::GetGlobalTransformSerial,
             "Get the monotonic native Transform storage revision")
        .def("_take_world_transform_publication",
             [](SceneManager &manager) {
                 return std::exchange(manager.CurrentWorld().transformPublicationPending, false);
             })
        .def(
            "get_last_frame_profile",
            [](const SceneManager &manager) {
                const auto &profile = manager.GetLastFrameProfile();
                py::dict result;
                result["editor_camera_ms"] = profile.editorCameraMs;
                result["editor_update_ms"] = profile.editorUpdateMs;
                result["pending_starts_ms"] = profile.pendingStartsMs;
                result["sync_external_moves_ms"] = profile.syncExternalMovesMs;
                result["sync_colliders_ms"] = profile.syncCollidersMs;
                result["fixed_update_ms"] = profile.fixedUpdateMs;
                result["physics_step_ms"] = profile.physicsStepMs;
                result["physics_prepare_ms"] = profile.physicsPrepareMs;
                result["physics_ccd_ms"] = profile.physicsCCDMs;
                result["physics_jolt_ms"] = profile.physicsJoltMs;
                result["physics_finish_ms"] = profile.physicsFinishMs;
                result["physics_events_ms"] = profile.physicsEventsMs;
                result["sync_rigidbodies_ms"] = profile.syncRigidbodiesMs;
                result["interpolation_ms"] = profile.interpolationMs;
                result["gameplay_update_ms"] = profile.gameplayUpdateMs;
                result["late_update_ms"] = profile.lateUpdateMs;
                result["audio_ms"] = profile.audioMs;
                result["end_frame_ms"] = profile.endFrameMs;
                result["finalize_transforms_ms"] = profile.finalizeTransformsMs;
                result["render_publication_ms"] = profile.renderPublicationMs;
                result["render_world_extraction_ms"] = profile.renderWorldExtractionMs;
                result["render_view_capture_ms"] = profile.renderViewCaptureMs;
                result["gpu_fixed_wait_ms"] = profile.gpuFixedWaitMs;
                result["fixed_steps"] = profile.fixedSteps;
                result["collider_sync_candidates"] = profile.colliderSyncCandidates;
                result["rigidbody_sync_candidates"] = profile.rigidbodySyncCandidates;
                result["interpolation_candidates"] = profile.interpolationCandidates;
                result["contact_events"] = profile.contactEvents;
                result["queued_host_frames"] = manager.GetPendingRuntimeFrameCount();
                result["queued_simulation_seconds"] = manager.GetQueuedSimulationSeconds();
                return result;
            },
            "Return normalized timing and candidate counters for the most recent frame")
        .def(
            "get_fixed_step_timings",
            [](const SceneManager &manager) {
                const auto samples = manager.GetFixedStepTimings();
                py::list result;
                for (const auto &s : samples) {
                    py::dict row;
                    row["step_index"] = s.stepIndex;
                    row["simulation_epoch"] = s.simulationEpoch;
                    row["logical_frame"] = s.logicalFrame;
                    row["batched_ticks"] = s.batchedTicks;
                    row["admitted_ns"] = s.admittedNs;
                    row["fixed_update_start_ns"] = s.fixedUpdateStartNs;
                    row["fixed_update_end_ns"] = s.fixedUpdateEndNs;
                    row["physics_submit_ns"] = s.physicsSubmitNs;
                    row["physics_accepted_ns"] = s.physicsSubmission.acceptedNs;
                    row["physics_observed_ns"] = s.physicsSubmission.observedNs;
                    row["physics_wait_ns"] = s.physicsSubmission.waitNs;
                    row["physics_complete_ns"] = s.physicsCompleteNs;
                    row["physics_device_ns"] = s.physicsDeviceNs;
                    const auto &init = s.physicsInitialization;
                    row["physics_init_submit_ns"] = init.submitNs;
                    row["physics_init_complete_ns"] = init.completeNs;
                    row["physics_init_device_ns"] = init.deviceNs;
                    row["physics_init_device_available"] = init.deviceAvailable;
                    row["physics_init_count"] = init.count;
                    row["published_ns"] = s.publishedNs;
                    row["snapshot_published_ns"] = s.snapshotPublishedNs;
                    row["present_accepted_ns"] = s.presentAcceptedNs;
                    const auto deltaMs = [](uint64_t a, uint64_t b) {
                        return a != 0 && b >= a ? static_cast<double>(b - a) * 1e-6 : 0.0;
                    };
                    row["fixed_update_ms"] = deltaMs(s.fixedUpdateStartNs, s.fixedUpdateEndNs);
                    row["submit_queue_ms"] = deltaMs(s.fixedUpdateEndNs, s.physicsSubmitNs);
                    row["init_wall_ms"] = deltaMs(init.submitNs, init.completeNs);
                    row["init_device_ms"] = static_cast<double>(init.deviceNs) * 1e-6;
                    row["device_compute_ms"] = static_cast<double>(s.physicsDeviceNs) * 1e-6;
                    row["solver_wall_ms"] = deltaMs(s.physicsSubmitNs, s.physicsCompleteNs);
                    row["publish_delay_ms"] = deltaMs(s.physicsCompleteNs, s.publishedNs);
                    row["snapshot_delay_ms"] = deltaMs(s.publishedNs, s.snapshotPublishedNs);
                    row["present_delay_ms"] = deltaMs(s.snapshotPublishedNs, s.presentAcceptedNs);
                    row["step_wall_ms"] = deltaMs(s.admittedNs, s.publishedNs);
                    row["total_step_to_present_ms"] = deltaMs(s.admittedNs, s.presentAcceptedNs);
                    result.append(std::move(row));
                }
                return result;
            },
            "Return recent per-fixed-step lifecycle timestamps linking FixedUpdate, GPU/CPU physics, publication, "
            "snapshot, and presentation. Initialization covers only GPU layout initialization packets for this "
            "Fixed batch. The wall span includes intervening retries. Device time is zero if unavailable.")
        .def(
            "get_physics_readback_stats",
            [](const SceneManager &, bool reset) {
                py::list result;
                for (const auto &entry : physics::inxphygpu::SnapshotInxPhyGpuReadbackStats(reset)) {
                    py::dict item;
                    item["purpose"] = entry.purpose;
                    item["packets"] = entry.packets;
                    item["standalone_packets"] = entry.standalonePackets;
                    item["transfer_bytes"] = entry.transferBytes;
                    item["payload_bytes"] = entry.payloadBytes;
                    item["host_wait_ns"] = entry.hostWaitNs;
                    item["packet_wall_ns"] = entry.packetWallNs;
                    item["host_read_ns"] = entry.hostReadNs;
                    item["host_decode_ns"] = entry.hostDecodeNs;
                    item["host_wait_ms"] = static_cast<double>(entry.hostWaitNs) * 1e-6;
                    item["packet_wall_ms"] = static_cast<double>(entry.packetWallNs) * 1e-6;
                    item["host_read_ms"] = static_cast<double>(entry.hostReadNs) * 1e-6;
                    item["host_decode_ms"] = static_cast<double>(entry.hostDecodeNs) * 1e-6;
                    result.append(std::move(item));
                }
                return result;
            },
            py::arg("reset") = false,
            "Return per-purpose GPU physics readback packet counts, byte volumes, and host wait/read/decode times")
        .def("dont_destroy_on_load", &SceneManager::DontDestroyOnLoad, py::arg("game_object"),
             "Mark a root GameObject so it survives scene switches. Unity: DontDestroyOnLoad()");

    py::enum_<ResultTargetStatus>(m, "_ResultTargetStatus")
        .value("Ready", ResultTargetStatus::Ready)
        .value("Waiting", ResultTargetStatus::Waiting)
        .value("Stale", ResultTargetStatus::Stale)
        .value("Changed", ResultTargetStatus::Changed);
    py::class_<ResultTargetBatch>(m, "_ResultTargetBatch")
        .def(py::init<const std::vector<Component *> &>(), py::arg("components"))
        .def_property_readonly("handles", &ResultTargetBatch::Handles)
        .def("inspect", &ResultTargetBatch::Inspect, py::arg("manager"), py::arg("require_body_ready") = false,
             py::arg("collect") = false);

    // ComponentFactory — query registered native component types
    m.def("get_registered_component_types", &ComponentFactory::GetUserAddableTypeNames,
          "Get user-addable registered native component type names");
    m.def("_validate_prefab_native_records",
          [](const PythonDocument &document) { ValidatePrefabNativeRecords(document.value); });
    m.def("_rewrite_native_component_references", [](const std::string &typeName, const PythonDocument &document,
                                                     const py::function &rewrite) {
        auto candidate = document.value;
        ComponentFactory::RewriteDocumentComponentReferences(typeName, candidate, [&](const nlohmann::json &value) {
            return PythonToJson(rewrite(JsonToPython(value)));
        });
        return JsonToPython(candidate);
    });
}

} // namespace infernux::scene_binding
