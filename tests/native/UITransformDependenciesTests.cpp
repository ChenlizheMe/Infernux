#include <cassert>
#include <function/scene/RectTransformLayout.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/UITransformDependencies.h>
#include <glm/gtc/matrix_transform.hpp>

using namespace infernux;

static void TestRectLayoutsFollowTheirTransforms()
{
    TransformECSStore destination;
    auto root = std::make_unique<GameObject>("Migrating Canvas");
    auto child = std::make_unique<GameObject>("Migrating rectangle");
    auto *rootTransform = root->GetTransform();
    auto *childTransform = child->GetTransform();
    root->AttachChild(std::move(child));
    RectTransformLayout rootLayout(rootTransform);
    RectTransformLayout childLayout(childTransform);
    rootLayout.SetSizeDelta({400, 240});
    childLayout.SetAnchorMin({0, 0});
    childLayout.SetAnchorMax({1, 1});
    childLayout.SetSizeDelta({-10, -20});
    const bool driven = childLayout.DriveSize(rootTransform, {120, 0}, 1);
    assert(driven && childLayout.GetDriver() == rootTransform);

    rootTransform->MigrateToStore(destination);
    // Parent and child temporarily use different stores. The old wrappers
    // must still resolve both transforms and refresh the child's parent frame.
    assert(childLayout.GetDriver() == rootTransform);
    const bool cleared = childLayout.ClearDriver(rootTransform);
    assert(cleared);
    rootLayout.SetSizeDelta({500, 300});
    assert(childLayout.GetRect().z == 490 && childLayout.GetRect().w == 280);
    childTransform->MigrateToStore(destination);
    rootLayout.SetSizeDelta({600, 400});
    assert(childLayout.GetRect().z == 590 && childLayout.GetRect().w == 380);

    root.reset();
    bool expired = false;
    try {
        childLayout.Validate();
    } catch (const std::runtime_error &) {
        expired = true;
    }
    assert(expired);
}

static void TestFreeRectTranslationsRetainLayoutInputs(Scene *scene)
{
    auto &store = TransformECSStore::Instance();
    auto *root = scene->CreateGameObject("Translation Canvas");
    auto *child = scene->CreateGameObject("Stretched child");
    auto *nested = scene->CreateGameObject("Nested stretch");
    child->SetParent(root, false);
    nested->SetParent(child, false);
    RectTransformLayout rootLayout(root->GetTransform());
    RectTransformLayout childLayout(child->GetTransform());
    RectTransformLayout nestedLayout(nested->GetTransform());
    rootLayout.SetSizeDelta({400, 240});
    for (auto *layout : {&childLayout, &nestedLayout}) {
        layout->SetAnchorMin({0, 0});
        layout->SetAnchorMax({1, 1});
    }
    childLayout.SetSizeDelta({-10, -20});
    nestedLayout.SetSizeDelta({-30, -40});
    UITransformDependencies poses({child, nested}, {});
    const auto poseRevision = poses.Poll();
    auto inputRevision = store.RectLayoutInputRevision();
    const auto initialPosition = child->GetTransform()->GetLocalPosition();
    const auto initialRect = childLayout.GetRect();
    const auto nestedRect = nestedLayout.GetRect();
    childLayout.SetAnchoredPosition({12.25f, -4.5f});
    assert(store.RectLayoutInputRevision() == inputRevision);
    assert(child->GetTransform()->GetLocalPosition() != initialPosition);
    assert(childLayout.GetRect() == initialRect && nestedLayout.GetRect() == nestedRect);
    assert(poses.Poll() != poseRevision && !poses.GetChangedEntries().empty());
    childLayout.SetAnchoredPosition3D({19.5f, 8.25f, 7.f});
    assert(store.RectLayoutInputRevision() == inputRevision);
    assert(child->GetTransform()->GetLocalPosition().z == 7.f);
    assert(childLayout.GetRect() == initialRect && nestedLayout.GetRect() == nestedRect);

    rootLayout.SetSizeDelta({500, 300});
    assert(store.RectLayoutInputRevision() > inputRevision);
    assert(childLayout.GetRect().z == 490 && childLayout.GetRect().w == 280);
    assert(nestedLayout.GetRect().z == 460 && nestedLayout.GetRect().w == 240);

    // Auto-sized text owns only a size axis; moving it does not remeasure it.
    const bool sized = childLayout.DriveSize(child->GetTransform(), {180, 0}, 1);
    assert(sized);
    inputRevision = store.RectLayoutInputRevision();
    childLayout.SetAnchoredPosition({25, 17});
    assert(store.RectLayoutInputRevision() == inputRevision && childLayout.GetRect().z == 180);
    const bool cleared = childLayout.ClearDriver(child->GetTransform());
    assert(cleared);

    // A flow driver owns position too. Authoring a new position must request
    // layout again so the driver's arrangement can be restored.
    const bool arranged = childLayout.DriveRect(root->GetTransform(), {100, 60}, {10, 20});
    assert(arranged);
    inputRevision = store.RectLayoutInputRevision();
    childLayout.SetAnchoredPosition({31, 19});
    assert(store.RectLayoutInputRevision() > inputRevision);
    inputRevision = store.RectLayoutInputRevision();
    childLayout.SetAnchoredPosition3D({32, 20, 9});
    assert(store.RectLayoutInputRevision() > inputRevision);
    inputRevision = store.RectLayoutInputRevision();
    rootLayout.SetPivot({.25f, .75f});
    assert(store.RectLayoutInputRevision() > inputRevision);
}

int main()
{
    auto &manager = SceneManager::Instance();
    auto *scene = manager.CreateScene("UI dependencies");
    TestRectLayoutsFollowTheirTransforms();
    TestFreeRectTranslationsRetainLayoutInputs(scene);
    auto *object = scene->CreateGameObject("World UI");
    auto &store = TransformECSStore::Instance();
    UITransformDependencies world({}, {object});
    UITransformDependencies screen({object}, {});
    auto worldRevision = world.Poll();
    auto screenRevision = screen.Poll();
    assert(world.GetChangedEntries() == std::vector<uint32_t>{0});
    assert(screen.GetChangedEntries() == std::vector<uint32_t>{0});

    auto *heldParent = scene->CreateGameObject("Held parent");
    auto *heldChild = scene->CreateGameObject("Held child");
    heldChild->SetParent(heldParent, false);
    heldChild->GetTransform()->SetLocalPosition(2, 0, 0);
    store.BeginFrameCache();
    (void)store.EndFrameCache();
    const auto unchangedSerial = store.GetGlobalTransformSerial();
    store.BeginFrameCache();
    heldParent->GetTransform()->SetWorldPosition(glm::vec3(0));
    heldParent->GetTransform()->SetWorldRotation(glm::quat(1, 0, 0, 0));
    (void)store.EndFrameCache();
    assert(store.GetGlobalTransformSerial() == unchangedSerial);
    store.BeginFrameCache();
    // The child resolves its local position at the call and follows its parent.
    heldChild->GetTransform()->SetWorldPosition(glm::vec3(2, 0, 0));
    heldParent->GetTransform()->SetWorldPosition(glm::vec3(3, 0, 0));
    (void)store.EndFrameCache();
    assert(heldChild->GetTransform()->GetWorldPosition() == glm::vec3(5, 0, 0));
    assert(heldChild->GetTransform()->GetLocalPosition() == glm::vec3(2, 0, 0));

    store.BeginFrameCache();
    const auto serial = store.GetGlobalTransformSerial();
    for (int index = 1; index <= 4; ++index) {
        object->GetTransform()->SetPosition(float(index), 2.0f, 3.0f);
        // Authored changes have not yet advanced the committed transform serial.
        assert(store.GetGlobalTransformSerial() == serial);
        const auto current = world.Poll();
        assert(current != worldRevision);
        assert(world.GetChangedEntries() == std::vector<uint32_t>{0});
        assert(world.Poll() == current);
        assert(world.GetChangedEntries().empty());
        worldRevision = current;
        // Local getters expose the same live pose before the frame commit.
        const auto currentScreen = screen.Poll();
        assert(currentScreen != screenRevision);
        assert(screen.GetChangedEntries() == std::vector<uint32_t>{0});
        assert(screen.Poll() == currentScreen);
        assert(screen.GetChangedEntries().empty());
        screenRevision = currentScreen;
    }
    (void)store.EndFrameCache();
    assert(world.Poll() == worldRevision);
    assert(screen.Poll() == screenRevision);
    assert(screen.GetChangedEntries().empty());
    object->GetTransform()->SetPosition(0.0f, 0.0f, 0.0f);
    object->SetLayer(31);
    auto hit = world.ProjectWorldRay({0.25f, -0.1f, 2.0f}, {0, 0, -1}, 0x80000000u)[0];
    assert(std::abs(hit[0] - 0.25) < 1e-6 && std::abs(hit[1] + 0.1) < 1e-6 && hit[2] == 2.0);
    hit = world.ProjectWorldRay({0, 0, 2}, {1, 0, 0}, 0xffffffffu)[0];
    assert(std::isnan(hit[0]));
    hit = world.ProjectWorldRay({0, 0, 2}, {0, 0, 1}, 0xffffffffu)[0];
    assert(std::isnan(hit[0]));
    hit = world.ProjectWorldRay({0, 0, 2}, {0, 0, -1}, 1u)[0];
    assert(std::isnan(hit[0]));
    store.BeginFrameCache();
    for (int index = 1; index <= 4; ++index) {
        object->GetTransform()->SetPosition(float(index), 0, 0);
        hit = world.ProjectWorldRay({0, 0, 2}, {0, 0, -1}, 0xffffffffu)[0];
        assert(hit[0] == -double(index)); // Unbounded, live, pre-commit drag coordinates.
    }
    (void)store.EndFrameCache();
    auto *sibling = scene->CreateGameObject("Unrelated UI");
    UITransformDependencies mixed({object, sibling}, {object, sibling});
    mixed.Poll();
    assert((mixed.GetChangedEntries() == std::vector<uint32_t>{0, 1, 2, 3}));
    auto revision = mixed.Poll();
    assert(mixed.GetChangedEntries().empty());
    sibling->GetTransform()->SetPosition(3, 4, 5);
    assert(mixed.Poll() != revision);
    assert((mixed.GetChangedEntries() == std::vector<uint32_t>{1, 3}));
    revision = mixed.Poll();
    // Layers affect only world geometry, even without a changed pose serial.
    sibling->SetLayer(7);
    assert(mixed.Poll() != revision);
    assert(mixed.GetChangedEntries() == std::vector<uint32_t>{3});
    sibling->GetTransform()->SetPosition(3, 4, 9);
    mixed.Poll();
    assert(mixed.GetChangedEntries() == std::vector<uint32_t>{3});
    const auto beforeScale = mixed.Poll();
    sibling->GetTransform()->SetLocalScale(2, 3, 4);
    revision = mixed.Poll();
    assert(revision != beforeScale);
    assert(mixed.GetChangedEntries() == std::vector<uint32_t>{1}); // Screen entry only.
    assert(mixed.Poll() == revision);
    assert(mixed.GetChangedEntries().empty());
    // Local Z scale remains outside screen geometry, just like World UI scale.
    sibling->GetTransform()->SetLocalScale(2, 3, 9);
    assert(mixed.Poll() == revision);
    assert(mixed.GetChangedEntries().empty());
    UITransformDependencies scaleIgnoredWorld({}, {sibling});
    const auto worldBeforeScale = scaleIgnoredWorld.Poll();
    store.BeginFrameCache();
    for (const auto &scale : {glm::vec3(.7f, .7f, 9), glm::vec3(2, .5f, 9), glm::vec3(0, .5f, 9)}) {
        sibling->GetTransform()->SetLocalScale(scale);
        const auto current = mixed.Poll();
        assert(current != revision);
        assert(mixed.GetChangedEntries() == std::vector<uint32_t>{1});
        assert(mixed.Poll() == current);
        assert(mixed.GetChangedEntries().empty());
        assert(scaleIgnoredWorld.Poll() == worldBeforeScale);
        assert(scaleIgnoredWorld.GetChangedEntries().empty());
        revision = current;
    }
    (void)store.EndFrameCache();
    assert(mixed.Poll() == revision);
    assert(mixed.GetChangedEntries().empty());
    auto *cameraPolicyObject = scene->CreateGameObject("Billboard UI");
    cameraPolicyObject->GetTransform()->SetPosition(0, 0, -2);
    cameraPolicyObject->GetTransform()->SetLocalEulerAngles(0, 90, 0);
    UITransformDependencies cameraPolicy({}, {cameraPolicyObject});
    const glm::mat4 view(1.f);
    const glm::mat4 perspective = glm::perspectiveRH_ZO(glm::radians(90.f), 1.f, .1f, 10.f);
    const auto projected = [&](uint8_t flags, const glm::mat4 &projection) {
        return cameraPolicy.ProjectWorldRayWithPolicies({0.1f, 0, 0}, {0, 0, -1}, 0xffffffffu, {flags}, view,
                                                        projection, 100.f)[0];
    };
    assert(std::isnan(projected(0, perspective)[0]));
    auto billboardHit = projected(WorldUIBillboard, perspective);
    assert(std::abs(billboardHit[0] - .1) < 1e-5 && std::abs(billboardHit[2] - 2.) < 1e-5);
    auto fixedHit = projected(WorldUIBillboard | WorldUIConstantScreenSize, perspective);
    assert(std::abs(fixedHit[0] - .025) < 1e-5);
    const glm::mat4 orthographic = glm::orthoRH_ZO(-1.f, 1.f, -1.f, 1.f, .1f, 10.f);
    fixedHit = projected(WorldUIBillboard | WorldUIConstantScreenSize, orthographic);
    assert(std::abs(fixedHit[0] - .05) < 1e-5);
    manager.UnloadAllScenes();
    bool stale = false;
    try {
        world.Poll();
    } catch (const std::runtime_error &) {
        stale = true;
    }
    assert(stale);
    return 0;
}
