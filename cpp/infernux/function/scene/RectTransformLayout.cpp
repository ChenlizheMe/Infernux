#include "RectTransformLayout.h"
#include "Transform.h"
#include <stdexcept>

namespace infernux
{
namespace
{
glm::vec2 Vector(ui::RectPoint value)
{
    return {value[0], value[1]};
}

Transform *DriverOwner(Transform *owner, uint64_t token)
{
    if (owner->GetLifetimeGeneration() == token)
        return owner;
    auto *parent = owner->GetParent();
    return parent && parent->GetLifetimeGeneration() == token ? parent : nullptr;
}

void ParentFrame(Transform *owner, ui::RectTransformState &state)
{
    auto *parent = owner->GetParent();
    const auto *layout = parent ? parent->Store().GetRectLayout(parent->GetECSHandle()) : nullptr;
    state.screenSpace = state.unitMode == ui::RectUnitMode::ScreenCanvas || (layout && layout->screenSpace);
    if (state.unitMode != ui::RectUnitMode::Explicit) {
        const float scale = state.screenSpace ? 1.f : .01f;
        if (state.positionScale != scale) {
            auto &store = owner->Store();
            const auto handle = owner->GetECSHandle();
            store.SetRectLayoutZ(handle, store.GetLocalPosition(handle).z * (scale / state.positionScale));
            state.positionScale = scale;
        }
    }
    if (layout) {
        const auto rect = ui::CompileRectLayout(layout->spec).rect;
        state.spec.parentSize = {rect[2], rect[3]};
        state.spec.parentPivot = layout->spec.pivot;
        state.drivenParent = layout->drive.has_value() || layout->drivenParent;
        if (state.drivenParent) {
            const auto authored = layout->AuthoringSpec();
            const auto rect = ui::CompileRectLayout(authored).rect;
            state.authoringParentSize = {rect[2], rect[3]};
            state.authoringParentPivot = authored.pivot;
        }
    } else {
        state.spec.parentSize = {};
        state.spec.parentPivot = {.5f, .5f};
        state.drivenParent = false;
    }
    state.RefreshReference();
}

void ResolvePendingPositions(Transform *root)
{
    if (!root->Store().GetRectLayout(root->GetECSHandle()))
        return;
    (void)root->GetLocalPosition();
    for (size_t index = 0; index < root->GetChildCount(); ++index)
        ResolvePendingPositions(root->GetChild(index));
}
} // namespace

RectTransformLayout::RectTransformLayout(Transform *owner)
{
    auto &store = owner->Store();
    const auto handle = owner->GetECSHandle();
    if (!store.GetRectLayout(handle)) {
        const auto position = owner->GetLocalPosition();
        auto &state = store.EnableRectLayout(handle);
        ParentFrame(owner, state);
        state.SetLocalPosition({position.x, position.y});
        RefreshSubtree(owner);
    }
    m_owner = store.BindRectLayoutOwner(handle);
}

Transform *RectTransformLayout::Owner() const
{
    const auto owner = m_owner.lock();
    if (!owner)
        throw std::runtime_error("Rectangle layout outlived its Transform");
    return owner->transform;
}

ui::RectTransformState &RectTransformLayout::State(Transform &owner)
{
    (void)owner.GetLocalPosition();
    return *owner.Store().GetRectLayout(owner.GetECSHandle());
}

ui::RectTransformState &RectTransformLayout::State() const
{
    return State(*Owner());
}

void RectTransformLayout::Validate() const
{
    (void)Owner();
}

ui::RectLayoutGeometry RectTransformLayout::Geometry() const
{
    return ui::CompileRectLayout(State().spec);
}
glm::vec2 RectTransformLayout::GetAnchorMin() const
{
    return Vector(State().spec.anchorMin);
}
glm::vec2 RectTransformLayout::GetAnchorMax() const
{
    return Vector(State().spec.anchorMax);
}
glm::vec2 RectTransformLayout::GetPivot() const
{
    return Vector(State().spec.pivot);
}
glm::vec2 RectTransformLayout::GetSizeDelta() const
{
    return Vector(State().spec.sizeDelta);
}
glm::vec2 RectTransformLayout::GetAnchoredPosition() const
{
    return Vector(State().spec.anchoredPosition);
}
glm::vec3 RectTransformLayout::GetAnchoredPosition3D() const
{
    const auto position = GetAnchoredPosition();
    return {position, Owner()->GetLocalPosition().z / State().positionScale};
}
glm::vec4 RectTransformLayout::GetRect() const
{
    const auto rect = Geometry().rect;
    return {rect[0], rect[1], rect[2], rect[3]};
}

glm::vec4 RectTransformLayout::GetAuthoringRect() const
{
    const auto rect = ui::CompileRectLayout(State().AuthoringSpec()).rect;
    return {rect[0], rect[1], rect[2], rect[3]};
}

Transform *RectTransformLayout::GetDriver() const
{
    auto *owner = Owner();
    const auto &state = State(*owner);
    return state.drive ? DriverOwner(owner, state.drive->owner) : nullptr;
}
glm::vec2 RectTransformLayout::GetOffsetMin() const
{
    return Vector(Geometry().offsetMin);
}
glm::vec2 RectTransformLayout::GetOffsetMax() const
{
    return Vector(Geometry().offsetMax);
}
uint64_t RectTransformLayout::GetRevision() const
{
    return State().revision;
}
float RectTransformLayout::GetPositionScale() const
{
    return State().positionScale;
}

void RectTransformLayout::SetPositionScale(float scale)
{
    if (!std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Rectangle position scale must be positive and finite");
    auto *owner = Owner();
    auto &state = State(*owner);
    if (state.positionScale == scale && state.unitMode == ui::RectUnitMode::Explicit)
        return;
    const auto position = owner->GetLocalPosition();
    state.unitMode = ui::RectUnitMode::Explicit;
    state.positionScale = scale;
    owner->Store().MarkRectLayoutInputChanged(owner->GetECSHandle());
    state.SetLocalPosition({position.x, position.y});
    RefreshSubtree(owner);
}

int RectTransformLayout::GetUnitMode() const
{
    return static_cast<int>(State().unitMode);
}

void RectTransformLayout::SetUnitMode(int mode)
{
    if (mode < 0 || mode > 2)
        throw std::invalid_argument("Unknown rectangle unit mode");
    auto *owner = Owner();
    auto &state = State(*owner);
    const auto value = static_cast<ui::RectUnitMode>(mode);
    if (state.unitMode == value)
        return;
    const auto position = owner->GetLocalPosition();
    state.unitMode = value;
    ParentFrame(owner, state);
    state.SetLocalPosition({position.x, position.y});
    auto &store = owner->Store();
    store.SetRectLayoutZ(owner->GetECSHandle(), position.z);
    store.MarkRectLayoutInputChanged(owner->GetECSHandle());
    RefreshSubtree(owner);
}

std::pair<glm::vec4, glm::vec2> RectTransformLayout::ResolveParent(glm::vec2 size, glm::vec2 pivot) const
{
    auto state = State();
    state.spec.parentSize = {size.x, size.y};
    state.spec.parentPivot = {pivot.x, pivot.y};
    state.positionScale = 1;
    state.RefreshReference();
    const auto rect = ui::CompileRectLayout(state.spec).rect;
    return {{rect[0], rect[1], rect[2], rect[3]}, Vector(state.LocalPosition())};
}

std::array<glm::vec3, 4> RectTransformLayout::GetLocalCorners() const
{
    const auto geometry = Geometry();
    std::array<glm::vec3, 4> result;
    for (size_t index = 0; index < 4; ++index) {
        const auto &point = geometry.localCorners[index];
        result[index] = {point[0], point[1], point[2]};
    }
    return result;
}

std::array<glm::vec3, 4> RectTransformLayout::GetWorldCorners() const
{
    auto result = GetLocalCorners();
    const auto *owner = Owner();
    const auto scale = State().positionScale;
    for (auto &point : result)
        point = owner->TransformPoint(point * scale);
    return result;
}

void RectTransformLayout::RefreshSubtree(Transform *root, bool authored)
{
    auto &store = root->Store();
    auto *state = store.GetRectLayout(root->GetECSHandle());
    if (!state)
        return;
    if (state->drive && !DriverOwner(root, state->drive->owner))
        state->EndDrive();
    ParentFrame(root, *state);
    state->revision = store.NextRectLayoutRevision();
    store.ApplyRectLayout(root->GetECSHandle(), authored);
    for (size_t index = 0; index < root->GetChildCount(); ++index)
        RefreshSubtree(root->GetChild(index), authored);
}

bool RectTransformLayout::ApplyDrive(Transform *driver, glm::vec2 size, const glm::vec2 *position, uint8_t sizeMask)
{
    auto *owner = Owner();
    if (driver != owner && driver != owner->GetParent())
        throw std::invalid_argument("Rectangle driver must own this frame or its direct parent");
    auto &state = State(*owner);
    const auto token = driver->GetLifetimeGeneration();
    if (state.drive && state.drive->owner != token)
        throw std::runtime_error("Rectangle already belongs to another layout driver");
    const auto previous = state.spec;
    const bool changedOwner =
        !state.drive || state.drive->position != (position != nullptr) || state.drive->sizeMask != sizeMask;
    ResolvePendingPositions(owner);
    state.BeginDrive(token, position != nullptr, sizeMask);
    for (size_t axis = 0; axis < 2; ++axis) {
        if (sizeMask & (1 << axis))
            state.spec.sizeDelta[axis] =
                size[axis] - state.spec.parentSize[axis] * (state.spec.anchorMax[axis] - state.spec.anchorMin[axis]);
        if (position)
            state.spec.anchoredPosition[axis] = (*position)[axis] - state.anchorReference[axis];
    }
    const bool changed = changedOwner || previous.sizeDelta != state.spec.sizeDelta ||
                         previous.anchoredPosition != state.spec.anchoredPosition;
    if (changed)
        RefreshSubtree(owner, false);
    return changed;
}

bool RectTransformLayout::DriveSize(Transform *driver, glm::vec2 size, uint8_t sizeMask)
{
    return ApplyDrive(driver, size, nullptr, sizeMask);
}
bool RectTransformLayout::DriveRect(Transform *driver, glm::vec2 size, glm::vec2 position)
{
    return ApplyDrive(driver, size, &position);
}

bool RectTransformLayout::ClearDriver(Transform *driver)
{
    auto *owner = Owner();
    auto &state = State(*owner);
    if (!state.drive || state.drive->owner != driver->GetLifetimeGeneration())
        return false;
    ResolvePendingPositions(owner);
    state.EndDrive();
    RefreshSubtree(owner, false);
    return true;
}

void RectTransformLayout::SetAuthoringSizeWithCurrentAnchors(int axis, float size)
{
    if (axis < 0 || axis > 1)
        throw std::out_of_range("Rectangle axis must be 0 or 1");
    auto *owner = Owner();
    auto &state = State(*owner);
    if (!state.drive || !(state.drive->sizeMask & (1 << axis))) {
        SetSizeWithCurrentAnchors(axis, size);
        return;
    }
    const auto authored = state.AuthoringSpec();
    const auto delta = size - authored.parentSize[axis] * (authored.anchorMax[axis] - authored.anchorMin[axis]);
    if (state.drive->sizeDelta[axis] == delta)
        return;
    state.drive->sizeDelta[axis] = delta;
    owner->Store().MarkRectLayoutInputChanged(owner->GetECSHandle());
    RefreshSubtree(owner, false);
}

void RectTransformLayout::SetAuthoringLocalPosition(glm::vec3 position)
{
    auto *owner = Owner();
    auto &state = State(*owner);
    auto authored = state;
    authored.spec = state.AuthoringSpec();
    authored.RefreshReference();
    authored.SetLocalPosition({position.x, position.y});
    if (state.drive && state.drive->position)
        state.drive->anchoredPosition = authored.spec.anchoredPosition;
    else
        state.spec.anchoredPosition = authored.spec.anchoredPosition;
    auto &store = owner->Store();
    const auto handle = owner->GetECSHandle();
    store.SetRectLayoutZ(handle, position.z);
    store.MarkRectLayoutInputChanged(handle);
    store.ApplyRectLayout(handle, false);
}

void RectTransformLayout::SetDimension(ui::RectPoint ui::RectLayoutSpec::*field, glm::vec2 value)
{
    auto *owner = Owner();
    auto &spec = State(*owner).spec;
    const ui::RectPoint point{value.x, value.y};
    if (spec.*field == point)
        return;
    ResolvePendingPositions(owner);
    spec.*field = point;
    owner->Store().MarkRectLayoutInputChanged(owner->GetECSHandle());
    RefreshSubtree(owner);
}

void RectTransformLayout::SetAnchorMin(glm::vec2 value)
{
    SetDimension(&ui::RectLayoutSpec::anchorMin, value);
}
void RectTransformLayout::SetAnchorMax(glm::vec2 value)
{
    SetDimension(&ui::RectLayoutSpec::anchorMax, value);
}
void RectTransformLayout::SetPivot(glm::vec2 value)
{
    SetDimension(&ui::RectLayoutSpec::pivot, value);
}
void RectTransformLayout::SetSizeDelta(glm::vec2 value)
{
    SetDimension(&ui::RectLayoutSpec::sizeDelta, value);
}

void RectTransformLayout::SetAnchoredPosition(glm::vec2 value)
{
    auto *owner = Owner();
    auto &state = State(*owner);
    if (state.spec.anchoredPosition == ui::RectPoint{value.x, value.y})
        return;
    state.spec.anchoredPosition = {value.x, value.y};
    auto &store = owner->Store();
    // Match TransformECSStore::UpdateRectLocalPosition: only a position
    // owned by a layout driver needs another layout publication. A free
    // translation changes the native pose, never sizing or flow inputs.
    if (state.drive && state.drive->position)
        store.MarkRectLayoutInputChanged(owner->GetECSHandle());
    store.ApplyRectLayout(owner->GetECSHandle());
}

void RectTransformLayout::SetAnchoredPosition3D(glm::vec3 value)
{
    if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z))
        return;
    auto *owner = Owner();
    auto &state = State(*owner);
    state.spec.anchoredPosition = {value.x, value.y};
    auto &store = owner->Store();
    const auto handle = owner->GetECSHandle();
    if (state.drive && state.drive->position)
        store.MarkRectLayoutInputChanged(handle);
    // Preserve the authored XY parameterization while updating ordinary local Z.
    store.SetRectLayoutZ(handle, value.z * state.positionScale);
    store.ApplyRectLayout(handle);
}

void RectTransformLayout::SetOffsetMin(glm::vec2 value)
{
    const auto delta = value - GetOffsetMin();
    const auto pivot = GetPivot();
    SetSizeDelta(GetSizeDelta() - delta);
    SetAnchoredPosition(GetAnchoredPosition() + delta * (glm::vec2(1) - pivot));
}

void RectTransformLayout::SetOffsetMax(glm::vec2 value)
{
    const auto delta = value - GetOffsetMax();
    const auto pivot = GetPivot();
    SetSizeDelta(GetSizeDelta() + delta);
    SetAnchoredPosition(GetAnchoredPosition() + delta * pivot);
}

void RectTransformLayout::SetSizeWithCurrentAnchors(int axis, float size)
{
    if (axis < 0 || axis > 1)
        throw std::out_of_range("Rectangle axis must be 0 or 1");
    const auto &spec = State().spec;
    auto delta = GetSizeDelta();
    delta[axis] = size - spec.parentSize[axis] * (spec.anchorMax[axis] - spec.anchorMin[axis]);
    SetSizeDelta(delta);
}

void RectTransformLayout::SetInsetAndSizeFromParentEdge(int edge, float inset, float size)
{
    if (edge < 0 || edge > 3)
        throw std::out_of_range("Rectangle edge must be 0 through 3");
    const int axis = edge >= 2 ? 1 : 0;
    const bool end = edge == 1 || edge == 2;
    auto minimum = GetAnchorMin(), maximum = GetAnchorMax(), delta = GetSizeDelta();
    minimum[axis] = maximum[axis] = end ? 1.f : 0.f;
    SetAnchorMin(minimum);
    SetAnchorMax(maximum);
    delta[axis] = size;
    SetSizeDelta(delta);
    auto position = GetAnchoredPosition();
    const auto pivot = GetPivot();
    position[axis] = end ? -inset - size * (1 - pivot[axis]) : inset + size * pivot[axis];
    SetAnchoredPosition(position);
}
} // namespace infernux
