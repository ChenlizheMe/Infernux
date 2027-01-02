/**
 * @file ScenePicker.cpp
 * @brief Picking for the Scene view.
 *
 * Object picking combines collider hits with render bounds. Component icons
 * use their projected quads, and transform gizmos use axes and plane handles.
 */

#include "Infernux.h"

#include <algorithm>
#include <cmath>
#include <core/config/MathConstants.h>
#include <function/renderer/EditorTools.h>
#include <function/renderer/GizmosDrawCallBuffer.h>
#include <function/renderer/InxRenderer.h>
#include <function/renderer/SceneIconPicking.h>
#include <function/renderer/SceneRenderGraph.h>
#include <function/scene/Collider.h>
#include <function/scene/MeshRenderer.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/SkinnedMeshRenderer.h>
#include <function/scene/physics/PhysicsECSStore.h>
#include <function/scene/physics/PhysicsWorld.h>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#ifndef GLM_ENABLE_EXPERIMENTAL
#define GLM_ENABLE_EXPERIMENTAL
#endif
#include <glm/gtx/intersect.hpp>
#include <limits>
#include <tuple>
#include <unordered_set>

namespace infernux
{

// ----------------------------------
// Shared picking helpers
// ----------------------------------

/// Collect icon hits using the same projected quad size as the render pass.
static void CollectIconHits(InxRenderer *rendererPtr, const glm::vec2 &screenPoint, const glm::vec2 &displayedSize,
                            const glm::vec3 &rayOrigin, const glm::vec3 &rayDirection, Camera *camera,
                            std::vector<std::pair<float, uint64_t>> &hits)
{
    if (!rendererPtr || !camera || displayedSize.x <= 0.0f || displayedSize.y <= 0.0f)
        return;
    GizmosDrawCallBuffer *buf = rendererPtr->GetGizmosDrawCallBuffer();
    if (!buf || !buf->HasIconData())
        return;

    const auto &icons = buf->GetIconEntries();

    // Match the unjittered Scene overlay, including when the displayed image
    // is temporarily stretched during a viewport resize.
    glm::mat4 cameraToWorld = camera->GetCameraToWorldMatrix();
    glm::mat4 view = camera->GetViewMatrix();
    glm::mat4 projection = camera->GetProjectionMatrix();
    uint32_t renderHeight = static_cast<uint32_t>(displayedSize.y);
    if (SceneRenderGraph *graph = rendererPtr->GetSceneRenderGraph()) {
        if (graph->HasCachedCameraVP()) {
            view = graph->GetCachedView();
            projection = graph->GetEditorOverlayProjection();
            cameraToWorld = glm::inverse(view);
        }
        const uint32_t graphHeight = graph->GetRenderViewContext().height;
        if (graphHeight != 0)
            renderHeight = graphHeight;
    }
    const float displayScale = rendererPtr->GetDisplayScale();
    for (const auto &icon : icons) {
        const float t = glm::dot(icon.position - rayOrigin, rayDirection);
        if (t < 0.0f)
            continue;
        const auto projected =
            ProjectSceneIcon(icon.position, cameraToWorld, view, projection, renderHeight, displayScale, displayedSize);
        if (!projected || !SceneIconContains(*projected, screenPoint))
            continue;
        hits.emplace_back(t, icon.objectId);
    }
}

static bool IntersectRayAabb(const glm::vec3 &rayOrigin, const glm::vec3 &rayDirection, const glm::vec3 &boundsMin,
                             const glm::vec3 &boundsMax, float &outDistance)
{
    float tMin = 0.0f;
    float tMax = std::numeric_limits<float>::max();

    for (int axis = 0; axis < 3; ++axis) {
        float origin = rayOrigin[axis];
        float direction = rayDirection[axis];
        float minV = boundsMin[axis];
        float maxV = boundsMax[axis];

        if (std::abs(direction) < 1e-8f) {
            if (origin < minV || origin > maxV)
                return false;
            continue;
        }

        float invDir = 1.0f / direction;
        float t1 = (minV - origin) * invDir;
        float t2 = (maxV - origin) * invDir;
        if (t1 > t2)
            std::swap(t1, t2);

        tMin = std::max(tMin, t1);
        tMax = std::min(tMax, t2);
        if (tMin > tMax)
            return false;
    }

    outDistance = (tMin >= 0.0f) ? tMin : tMax;
    return outDistance >= 0.0f;
}

// A single GPU pixel identifies the visible surface. Cycling through the
// surfaces behind it also needs their actual depth, not the fronts of AABBs.
static bool RefineMeshHit(const MeshRenderer &renderer, const glm::vec3 &origin, const glm::vec3 &direction,
                          float &distance)
{
    // Deformed or device-only geometry has no matching CPU triangle stream.
    if (renderer.HasVertexBuffer() || dynamic_cast<const SkinnedMeshRenderer *>(&renderer))
        return true;
    const bool inlineMesh = renderer.HasInlineMesh();
    const auto geometry = inlineMesh ? nullptr : renderer.GetAssetGeometry();
    if (!inlineMesh && !geometry)
        return true;
    const auto &vertices = inlineMesh ? renderer.GetInlineVertices() : geometry->vertices;
    const auto &indices = inlineMesh ? renderer.GetInlineIndices() : geometry->indices;
    if (vertices.empty() || indices.empty())
        return true;

    const auto world = renderer.ResolveRenderWorldMatrix(renderer.GetGameObject()->GetTransform()->GetWorldMatrix());
    const auto model = renderer.ResolveSubmeshWorldMatrix(world);
    if (glm::determinant(glm::mat3(model)) == 0.0f)
        return true;
    const auto inverse = glm::inverse(model);
    const glm::vec3 localOrigin(inverse * glm::vec4(origin, 1.0f));
    // Leave the direction unnormalized so all distances stay in world units.
    const glm::vec3 localDirection(inverse * glm::vec4(direction, 0.0f));
    float closest = std::numeric_limits<float>::infinity();
    auto intersect = [&](size_t start, size_t count) {
        const size_t end = std::min(start + count, indices.size());
        for (size_t i = start; i + 2 < end; i += 3) {
            const auto a = indices[i], b = indices[i + 1], c = indices[i + 2];
            if (a >= vertices.size() || b >= vertices.size() || c >= vertices.size())
                continue;
            glm::vec2 barycentric;
            float t;
            if (glm::intersectRayTriangle(localOrigin, localDirection, vertices[a].pos, vertices[b].pos, vertices[c].pos,
                                          barycentric, t) &&
                t >= 0.0f && t < closest)
                closest = t;
        }
    };
    if (geometry && (renderer.GetSubmeshIndex() >= 0 || renderer.GetNodeGroup() >= 0)) {
        for (size_t i = 0; i < geometry->subMeshes.size(); ++i) {
            const auto &part = geometry->subMeshes[i];
            if (renderer.GetSubmeshIndex() >= 0 ? static_cast<int>(i) == renderer.GetSubmeshIndex()
                                                : static_cast<int>(part.nodeGroup) == renderer.GetNodeGroup())
                intersect(part.indexStart, part.indexCount);
        }
    } else {
        intersect(0, indices.size());
    }
    distance = closest;
    return std::isfinite(closest);
}

static void CollectMeshRendererHits(const glm::vec3 &rayOrigin, const glm::vec3 &rayDirection,
                                    std::vector<std::pair<float, uint64_t>> &hits, bool refine = false)
{
    const auto &renderers = SceneManager::Instance().GetActiveMeshRenderers();
    for (MeshRenderer *renderer : renderers) {
        if (!renderer || !renderer->IsEnabled())
            continue;

        GameObject *object = renderer->GetGameObject();
        if (!object || !object->IsActiveInHierarchy())
            continue;

        glm::vec3 boundsMin;
        glm::vec3 boundsMax;
        renderer->GetWorldBounds(boundsMin, boundsMax);

        float hitDistance = 0.0f;
        if (IntersectRayAabb(rayOrigin, rayDirection, boundsMin, boundsMax, hitDistance) &&
            (!refine || RefineMeshHit(*renderer, rayOrigin, rayDirection, hitDistance))) {
            hits.emplace_back(hitDistance, object->GetID());
        }
    }
}

// ----------------------------------
// Scene Picking
// ----------------------------------

/// Internal: Test gizmo handle proximity against a ray. Returns handle ID or 0.
static uint64_t TestGizmoAxes(const glm::vec3 &rayOrigin, const glm::vec3 &rayDirection, EditorTools *tools,
                              Transform *selTransform, Camera *camera, float viewportHeight)
{
    EditorTools::ToolMode toolMode = tools->GetToolMode();
    glm::vec3 objPos = selTransform->GetPosition();

    if (toolMode == EditorTools::ToolMode::Rect) {
        GameObject *object = selTransform->GetGameObject();
        const auto frame = tools->ResolveRectFrame(object, camera->GetTransform()->GetPosition());
        if (!frame.valid)
            return 0;
        const glm::vec3 &center = frame.center;
        const glm::vec3 &axisX = frame.axisU;
        const glm::vec3 &axisY = frame.axisV;
        const float halfWidth = frame.halfU;
        const float halfHeight = frame.halfV;

        const glm::vec3 normal = glm::normalize(glm::cross(axisX, axisY));
        const float denominator = glm::dot(rayDirection, normal);
        if (std::abs(denominator) < kEpsilon)
            return 0;
        const float planeT = glm::dot(center - rayOrigin, normal) / denominator;
        if (planeT < 0.0f)
            return 0;
        const glm::vec3 relative = rayOrigin + rayDirection * planeT - center;
        const float u = glm::dot(relative, axisX);
        const float v = glm::dot(relative, axisY);
        const float distance = glm::length(rayOrigin - center);
        const float worldPerPixel =
            (2.0f * distance * std::tan(glm::radians(camera->GetFieldOfView()) * 0.5f)) / viewportHeight;
        const float threshold = std::max(9.0f * worldPerPixel, 0.008f);

        struct RectCandidate
        {
            float u;
            float v;
            uint64_t id;
        };
        const RectCandidate corners[4] = {
            {-halfWidth, -halfHeight, EditorTools::RECT_BOTTOM_LEFT_ID},
            {halfWidth, -halfHeight, EditorTools::RECT_BOTTOM_RIGHT_ID},
            {-halfWidth, halfHeight, EditorTools::RECT_TOP_LEFT_ID},
            {halfWidth, halfHeight, EditorTools::RECT_TOP_RIGHT_ID},
        };
        float best = threshold * 1.35f;
        uint64_t picked = 0;
        for (const auto &corner : corners) {
            const float d = glm::length(glm::vec2(u - corner.u, v - corner.v));
            if (d < best) {
                best = d;
                picked = corner.id;
            }
        }
        if (picked != 0)
            return picked;
        if (std::abs(u + halfWidth) <= threshold && std::abs(v) <= halfHeight + threshold)
            return EditorTools::RECT_LEFT_ID;
        if (std::abs(u - halfWidth) <= threshold && std::abs(v) <= halfHeight + threshold)
            return EditorTools::RECT_RIGHT_ID;
        if (std::abs(v + halfHeight) <= threshold && std::abs(u) <= halfWidth + threshold)
            return EditorTools::RECT_BOTTOM_ID;
        if (std::abs(v - halfHeight) <= threshold && std::abs(u) <= halfWidth + threshold)
            return EditorTools::RECT_TOP_ID;
        if (std::abs(u) < halfWidth && std::abs(v) < halfHeight)
            return EditorTools::RECT_CENTER_ID;
        return 0;
    }

    float camDist = glm::length(rayOrigin - objPos);
    float scale = camDist * 0.15f * tools->GetHandleSize();
    if (scale < 0.01f)
        scale = 0.01f;

    float arrowLen = 1.0f * scale;

    constexpr float PIXEL_THRESHOLD = 12.0f;
    float tanHalfFov = std::tan(glm::radians(camera->GetFieldOfView()) * 0.5f);
    float worldPerPixel = (2.0f * camDist * tanHalfFov) / viewportHeight;
    float worldThreshold = PIXEL_THRESHOLD * worldPerPixel;

    static const glm::vec3 WORLD_AXIS_DIRS[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static const uint64_t AXIS_IDS[3] = {EditorTools::X_AXIS_ID, EditorTools::Y_AXIS_ID, EditorTools::Z_AXIS_ID};

    glm::vec3 localAxisDirs[3];
    const glm::vec3 *axisDirs = WORLD_AXIS_DIRS;
    if (tools->GetLocalMode()) {
        glm::quat worldRot = selTransform->GetWorldRotation();
        localAxisDirs[0] = worldRot * WORLD_AXIS_DIRS[0];
        localAxisDirs[1] = worldRot * WORLD_AXIS_DIRS[1];
        localAxisDirs[2] = worldRot * WORLD_AXIS_DIRS[2];
        axisDirs = localAxisDirs;
    }

    float bestDist = worldThreshold;
    uint64_t gizmoPickedId = 0;

    if (toolMode == EditorTools::ToolMode::Rotate) {
        constexpr float MAJOR_RADIUS = 0.85f;
        float ringRadius = MAJOR_RADIUS * scale;
        float ringThreshold = worldThreshold * 1.2f;
        bestDist = ringThreshold;

        for (int ai = 0; ai < 3; ++ai) {
            glm::vec3 normal = axisDirs[ai];
            float dDotN = glm::dot(rayDirection, normal);

            float tPlane;
            if (std::abs(dDotN) > kEpsilon) {
                tPlane = glm::dot(objPos - rayOrigin, normal) / dDotN;
            } else {
                tPlane = glm::dot(objPos - rayOrigin, rayDirection);
            }
            if (tPlane < 0.0f)
                tPlane = 0.0f;

            glm::vec3 P = rayOrigin + rayDirection * tPlane;
            glm::vec3 toP = P - objPos;
            glm::vec3 toPinPlane = toP - glm::dot(toP, normal) * normal;

            float lenInPlane = glm::length(toPinPlane);
            glm::vec3 Q;
            if (lenInPlane < 1e-8f) {
                glm::vec3 arbitrary = (std::abs(normal.x) < 0.9f) ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
                glm::vec3 perp = glm::normalize(glm::cross(normal, arbitrary));
                Q = objPos + perp * ringRadius;
            } else {
                Q = objPos + (toPinPlane / lenInPlane) * ringRadius;
            }

            float tQ = glm::dot(Q - rayOrigin, rayDirection);
            if (tQ < 0.0f)
                tQ = 0.0f;
            glm::vec3 closestOnRay = rayOrigin + rayDirection * tQ;
            float dist = glm::length(closestOnRay - Q);

            if (dist < bestDist) {
                bestDist = dist;
                gizmoPickedId = AXIS_IDS[ai];
            }
        }
    } else {
        // Scale: the uniform cube at the origin takes priority when the ray
        // hits its AABB — it sits where the three plane quads meet.
        if (toolMode == EditorTools::ToolMode::Scale) {
            const float half = EditorTools::CENTER_CUBE_HALF * scale;
            const glm::vec3 boundsMin = objPos - glm::vec3(half);
            const glm::vec3 boundsMax = objPos + glm::vec3(half);
            float centerHitT = 0.0f;
            if (IntersectRayAabb(rayOrigin, rayDirection, boundsMin, boundsMax, centerHitT)) {
                return EditorTools::CENTER_ID;
            }
        }

        // Translate / Scale: ray-to-line-segment proximity
        for (int ai = 0; ai < 3; ++ai) {
            glm::vec3 axisDir = axisDirs[ai];
            glm::vec3 segStart = objPos;

            glm::vec3 w = rayOrigin - segStart;
            float a = glm::dot(rayDirection, rayDirection);
            float b = glm::dot(rayDirection, axisDir);
            float c = glm::dot(axisDir, axisDir);
            float d = glm::dot(rayDirection, w);
            float e = glm::dot(axisDir, w);

            float denom = a * c - b * b;
            float t, s;
            if (std::abs(denom) < 1e-8f) {
                t = 0.0f;
                s = e / c;
            } else {
                t = (b * e - c * d) / denom;
                s = (a * e - b * d) / denom;
            }

            s = std::max(0.0f, std::min(s, arrowLen));
            t = glm::dot((segStart + axisDir * s) - rayOrigin, rayDirection);
            if (t < 0.0f)
                t = 0.0f;

            glm::vec3 closestOnRay = rayOrigin + rayDirection * t;
            glm::vec3 closestOnAxis = segStart + axisDir * s;
            float dist = glm::length(closestOnRay - closestOnAxis);

            if (dist < bestDist) {
                bestDist = dist;
                gizmoPickedId = AXIS_IDS[ai];
            }
        }

        // Translate and Scale share the three two-axis plane handles.
        if (toolMode == EditorTools::ToolMode::Translate || toolMode == EditorTools::ToolMode::Scale) {
            struct PlaneCandidate
            {
                glm::vec3 axisU;
                glm::vec3 axisV;
                uint64_t id;
            };

            const PlaneCandidate planes[3] = {
                {axisDirs[0], axisDirs[1], EditorTools::XY_PLANE_ID},
                {axisDirs[0], axisDirs[2], EditorTools::XZ_PLANE_ID},
                {axisDirs[1], axisDirs[2], EditorTools::YZ_PLANE_ID},
            };

            float bestPlaneT = std::numeric_limits<float>::max();
            uint64_t bestPlaneId = 0;
            for (const PlaneCandidate &plane : planes) {
                glm::vec3 normal = glm::normalize(glm::cross(plane.axisU, plane.axisV));
                float denom = glm::dot(rayDirection, normal);
                if (std::abs(denom) < kEpsilon) {
                    continue;
                }

                float tPlane = glm::dot(objPos - rayOrigin, normal) / denom;
                if (tPlane < 0.0f) {
                    continue;
                }

                glm::vec3 point = rayOrigin + rayDirection * tPlane;
                glm::vec3 rel = point - objPos;
                float u = glm::dot(rel, plane.axisU);
                float v = glm::dot(rel, plane.axisV);
                const float minCoord = EditorTools::PLANE_OFFSET * scale;
                const float maxCoord = (EditorTools::PLANE_OFFSET + EditorTools::PLANE_SIZE) * scale;

                if (u >= minCoord && u <= maxCoord && v >= minCoord && v <= maxCoord) {
                    if (tPlane < bestPlaneT) {
                        bestPlaneT = tPlane;
                        bestPlaneId = plane.id;
                    }
                }
            }

            if (bestPlaneId != 0) {
                gizmoPickedId = bestPlaneId;
            }
        }
    }

    return gizmoPickedId;
}

uint64_t Infernux::PickGizmoAxis(float screenX, float screenY, float viewportWidth, float viewportHeight)
{
    auto *world = SceneRenderBridge::Instance().GetEditorViewedWorld();
    if (!world)
        return 0;
    const WorldExecutionScope editorView(world);
    if (!m_renderer || viewportWidth <= 0.0f || viewportHeight <= 0.0f)
        return 0;

    EditorTools *tools = m_renderer->GetEditorTools();
    if (!tools || tools->GetToolMode() == EditorTools::ToolMode::None || m_selectedObjectId == 0)
        return 0;

    Camera *camera = SceneRenderBridge::Instance().GetEditorCamera();
    if (!camera)
        return 0;

    GameObject *selObj = SceneManager::Instance().FindRuntimeObjectByID(m_selectedObjectId);
    if (!selObj || !selObj->IsActiveInHierarchy() || !selObj->GetTransform())
        return 0;

    auto [rayOrigin, rayDirection] =
        camera->ScreenPointToRay(glm::vec2(screenX, screenY), viewportWidth, viewportHeight);

    return TestGizmoAxes(rayOrigin, rayDirection, tools, selObj->GetTransform(), camera, viewportHeight);
}

uint64_t Infernux::PickSceneObjectId(float screenX, float screenY, float viewportWidth, float viewportHeight)
{
    auto *world = SceneRenderBridge::Instance().GetEditorViewedWorld();
    if (!world)
        return 0;
    const WorldExecutionScope editorView(world);
    if (!CheckEngineValid("pick scene object")) {
        return 0;
    }

    if (viewportWidth <= 0.0f || viewportHeight <= 0.0f) {
        return 0;
    }

    Scene *scene = SceneManager::Instance().GetActiveScene();
    if (!scene) {
        return 0;
    }

    Camera *camera = SceneRenderBridge::Instance().GetEditorCamera();
    if (!camera) {
        return 0;
    }

    auto [rayOrigin, rayDirection] =
        camera->ScreenPointToRay(glm::vec2(screenX, screenY), viewportWidth, viewportHeight);

    // =========================================================================
    // Physics raycast against collider hits
    // =========================================================================
    float closestDistance = std::numeric_limits<float>::max();
    uint64_t pickedId = 0;

    if (PhysicsWorld::Instance().IsInitialized()) {
        PhysicsWorld::Instance().EnsureSceneBodiesRegistered(scene);

        RaycastHit hit;
        if (PhysicsWorld::Instance().Raycast(rayOrigin, rayDirection, 10000.0f, hit)) {
            if (hit.gameObject) {
                pickedId = hit.gameObject->GetID();
                closestDistance = hit.distance;
            }
        }
    }

    // =========================================================================
    // Visible renderer hits (Scene View should pick visible objects)
    // =========================================================================
    std::vector<std::pair<float, uint64_t>> rendererHits;
    CollectMeshRendererHits(rayOrigin, rayDirection, rendererHits);
    for (const auto &[dist, objId] : rendererHits) {
        if (dist < closestDistance) {
            closestDistance = dist;
            pickedId = objId;
        }
    }

    // =========================================================================
    // Gizmo proximity test (absolute priority — gizmos are always on top)
    // =========================================================================
    if (m_renderer) {
        EditorTools *tools = m_renderer->GetEditorTools();
        bool gizmoTestActive = tools && tools->GetToolMode() != EditorTools::ToolMode::None && m_selectedObjectId != 0;

        if (gizmoTestActive) {
            GameObject *selObj = SceneManager::Instance().FindRuntimeObjectByID(m_selectedObjectId);
            if (selObj && selObj->IsActiveInHierarchy() && selObj->GetTransform()) {
                uint64_t gizmoId =
                    TestGizmoAxes(rayOrigin, rayDirection, tools, selObj->GetTransform(), camera, viewportHeight);
                if (gizmoId != 0) {
                    return gizmoId;
                }
            }
        }
    }

    // =========================================================================
    // Component icon picking (lights, cameras, etc.)
    // =========================================================================
    if (m_renderer) {
        std::vector<std::pair<float, uint64_t>> iconHits;
        CollectIconHits(m_renderer.get(), {screenX, screenY}, {viewportWidth, viewportHeight}, rayOrigin, rayDirection,
                        camera, iconHits);
        for (const auto &[dist, objId] : iconHits) {
            if (dist < closestDistance) {
                closestDistance = dist;
                pickedId = objId;
            }
        }
    }

    return pickedId;
}

std::vector<uint64_t> Infernux::PickSceneObjectIds(float screenX, float screenY, float viewportWidth,
                                                   float viewportHeight)
{
    std::vector<uint64_t> orderedIds;
    auto *world = SceneRenderBridge::Instance().GetEditorViewedWorld();
    if (!world)
        return orderedIds;
    const WorldExecutionScope editorView(world);

    if (!CheckEngineValid("pick scene objects")) {
        return orderedIds;
    }

    if (viewportWidth <= 0.0f || viewportHeight <= 0.0f) {
        return orderedIds;
    }

    Scene *scene = SceneManager::Instance().GetActiveScene();
    if (!scene) {
        return orderedIds;
    }

    Camera *camera = SceneRenderBridge::Instance().GetEditorCamera();
    if (!camera) {
        return orderedIds;
    }

    auto [rayOrigin, rayDirection] =
        camera->ScreenPointToRay(glm::vec2(screenX, screenY), viewportWidth, viewportHeight);

    std::vector<std::pair<float, uint64_t>> hits;
    hits.reserve(64);

    // This is the visual click stack. Invisible physics volumes are not
    // surfaces and must not intercept a click on a visible object.
    CollectMeshRendererHits(rayOrigin, rayDirection, hits, true);

    // Icon candidates
    CollectIconHits(m_renderer.get(), {screenX, screenY}, {viewportWidth, viewportHeight}, rayOrigin, rayDirection,
                    camera, hits);

    if (hits.empty()) {
        return orderedIds;
    }

    std::sort(hits.begin(), hits.end(), [](const std::pair<float, uint64_t> &a, const std::pair<float, uint64_t> &b) {
        return std::tie(a.first, a.second) < std::tie(b.first, b.second);
    });

    std::unordered_set<uint64_t> seen;
    seen.reserve(hits.size());
    for (const auto &entry : hits) {
        uint64_t objectId = entry.second;
        if (objectId == 0)
            continue;
        if (seen.insert(objectId).second) {
            orderedIds.push_back(objectId);
        }
    }

    return orderedIds;
}

std::vector<uint64_t> Infernux::PickSceneObjectsInRect(float x0, float y0, float x1, float y1, float viewportWidth,
                                                       float viewportHeight, const std::vector<uint64_t> &worldUiIds)
{
    auto *world = SceneRenderBridge::Instance().GetEditorViewedWorld();
    if (!world || !m_renderer || viewportWidth <= 0.0f || viewportHeight <= 0.0f)
        return {};
    const WorldExecutionScope editorView(world);
    auto *camera = SceneRenderBridge::Instance().GetEditorCamera();
    if (!camera)
        return {};

    // Project against the displayed image, which may be stretched while the render target resizes.
    auto *graph = m_renderer->GetSceneRenderGraph();
    const glm::mat4 vp = graph && graph->HasCachedCameraVP()
                             ? graph->GetEditorOverlayProjection() * graph->GetCachedView()
                             : camera->GetProjectionMatrix() * camera->GetViewMatrix();
    const glm::vec2 scale = 2.0f / glm::vec2(viewportWidth, viewportHeight);
    const glm::vec2 a = glm::vec2(x0, y0) * scale - 1.0f;
    const glm::vec2 b = glm::vec2(x1, y1) * scale - 1.0f;
    const glm::vec2 lower = glm::max(glm::min(a, b), glm::vec2(-1.0f));
    const glm::vec2 upper = glm::min(glm::max(a, b), glm::vec2(1.0f));
    std::vector<uint64_t> ids;
    auto collect = [&](uint64_t id, const glm::vec3 &point) {
        const glm::vec4 clip = vp * glm::vec4(point, 1.0f);
        if (id && clip.w > 0.0f && clip.z >= 0.0f && clip.z <= clip.w && clip.x >= lower.x * clip.w &&
            clip.x <= upper.x * clip.w && clip.y >= lower.y * clip.w && clip.y <= upper.y * clip.w)
            ids.push_back(id);
    };

    // Mere overlap would select a floor or wall underneath nearly every marquee.
    auto &manager = SceneManager::Instance();
    for (auto *renderer : manager.GetActiveMeshRenderers()) {
        auto *object = renderer->GetGameObject();
        if (!renderer->IsEnabled() || !object || !object->IsActiveInHierarchy())
            continue;
        glm::vec3 minimum, maximum;
        renderer->GetWorldBounds(minimum, maximum);
        collect(object->GetID(), (minimum + maximum) * 0.5f);
    }
    PhysicsECSStore::Instance().ForEachAliveCollider([&](const ColliderECSData &data) {
        auto *collider = data.owner;
        auto *object = collider ? collider->GetGameObject() : nullptr;
        if (object && collider->IsEnabled() && object->IsActiveInHierarchy() && !object->HasComponent<MeshRenderer>())
            collect(object->GetID(), object->GetTransform()->TransformPoint(data.center));
    });
    if (auto *buffer = m_renderer->GetGizmosDrawCallBuffer(); buffer && buffer->HasIconData()) {
        for (const auto &icon : buffer->GetIconEntries())
            collect(icon.objectId, icon.position);
    }
    for (uint64_t id : worldUiIds) {
        if (auto *object = manager.FindRuntimeObjectByID(id); object && object->IsActiveInHierarchy())
            collect(id, object->GetTransform()->GetPosition());
    }
    // Component registration order can change after undo. Keep the primary selection stable.
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

std::vector<uint64_t> Infernux::PickSceneIconObjectIds(float screenX, float screenY, float viewportWidth,
                                                       float viewportHeight)
{
    if (!CheckEngineValid("pick scene icons") || !m_renderer || viewportWidth <= 0.0f || viewportHeight <= 0.0f)
        return {};

    Camera *camera = SceneRenderBridge::Instance().GetEditorCamera();
    if (!camera)
        return {};

    const auto [rayOrigin, rayDirection] =
        camera->ScreenPointToRay(glm::vec2(screenX, screenY), viewportWidth, viewportHeight);
    std::vector<std::pair<float, uint64_t>> hits;
    CollectIconHits(m_renderer.get(), {screenX, screenY}, {viewportWidth, viewportHeight}, rayOrigin, rayDirection,
                    camera, hits);
    std::sort(hits.begin(), hits.end(),
              [](const auto &a, const auto &b) { return std::tie(a.first, a.second) < std::tie(b.first, b.second); });
    std::vector<uint64_t> ids;
    std::unordered_set<uint64_t> seen;
    for (const auto &[distance, objectId] : hits) {
        (void)distance;
        if (objectId != 0 && seen.insert(objectId).second)
            ids.push_back(objectId);
    }
    return ids;
}

// ============================================================================
// Editor Tools — highlight + world ray for Python-side gizmo interaction
// ============================================================================

void Infernux::SetEditorToolHighlight(int axis)
{
    if (!m_renderer) {
        return;
    }
    EditorTools *tools = m_renderer->GetEditorTools();
    if (!tools) {
        return;
    }

    EditorTools::HandleAxis ha = EditorTools::HandleAxis::None;
    switch (axis) {
    case 1:
        ha = EditorTools::HandleAxis::X;
        break;
    case 2:
        ha = EditorTools::HandleAxis::Y;
        break;
    case 3:
        ha = EditorTools::HandleAxis::Z;
        break;
    case 4:
        ha = EditorTools::HandleAxis::XY;
        break;
    case 5:
        ha = EditorTools::HandleAxis::XZ;
        break;
    case 6:
        ha = EditorTools::HandleAxis::YZ;
        break;
    case 7:
        ha = EditorTools::HandleAxis::Center;
        break;
    case 8:
        ha = EditorTools::HandleAxis::RectLeft;
        break;
    case 9:
        ha = EditorTools::HandleAxis::RectRight;
        break;
    case 10:
        ha = EditorTools::HandleAxis::RectBottom;
        break;
    case 11:
        ha = EditorTools::HandleAxis::RectTop;
        break;
    case 12:
        ha = EditorTools::HandleAxis::RectBottomLeft;
        break;
    case 13:
        ha = EditorTools::HandleAxis::RectBottomRight;
        break;
    case 14:
        ha = EditorTools::HandleAxis::RectTopLeft;
        break;
    case 15:
        ha = EditorTools::HandleAxis::RectTopRight;
        break;
    case 16:
        ha = EditorTools::HandleAxis::RectCenter;
        break;
    default:
        ha = EditorTools::HandleAxis::None;
        break;
    }
    tools->SetHighlightedAxis(ha);
}

void Infernux::SetEditorToolMode(int mode)
{
    if (!m_renderer)
        return;
    EditorTools *tools = m_renderer->GetEditorTools();
    if (!tools)
        return;

    EditorTools::ToolMode tm = EditorTools::ToolMode::None;
    switch (mode) {
    case 1:
        tm = EditorTools::ToolMode::Translate;
        break;
    case 2:
        tm = EditorTools::ToolMode::Rotate;
        break;
    case 3:
        tm = EditorTools::ToolMode::Scale;
        break;
    case 4:
        tm = EditorTools::ToolMode::Rect;
        break;
    default:
        tm = EditorTools::ToolMode::None;
        break;
    }
    tools->SetToolMode(tm);
    // Switching into Rect changes how selection is presented even though the
    // selected object itself is unchanged.
    m_renderer->RequestFullSpeedFrame();
}

int Infernux::GetEditorToolMode() const
{
    if (!m_renderer)
        return 0;
    EditorTools *tools = m_renderer->GetEditorTools();
    if (!tools)
        return 0;

    switch (tools->GetToolMode()) {
    case EditorTools::ToolMode::Translate:
        return 1;
    case EditorTools::ToolMode::Rotate:
        return 2;
    case EditorTools::ToolMode::Scale:
        return 3;
    case EditorTools::ToolMode::Rect:
        return 4;
    default:
        return 0;
    }
}

void Infernux::SetEditorToolLocalMode(bool local)
{
    if (!m_renderer)
        return;
    EditorTools *tools = m_renderer->GetEditorTools();
    if (!tools)
        return;
    tools->SetLocalMode(local);
}

std::tuple<float, float, float, float, float, float>
Infernux::ScreenToWorldRay(float screenX, float screenY, float viewportWidth, float viewportHeight)
{
    Camera *camera = SceneRenderBridge::Instance().GetEditorCamera();
    if (!camera || !camera->GetGameObject()) {
        return {0.f, 0.f, 0.f, 0.f, 0.f, -1.f};
    }

    auto [origin, dir] = camera->ScreenPointToRay(glm::vec2(screenX, screenY), viewportWidth, viewportHeight);

    return {origin.x, origin.y, origin.z, dir.x, dir.y, dir.z};
}

} // namespace infernux
