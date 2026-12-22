#pragma once

namespace infernux
{
class Scene;

// Resolve saved source materials before capturing an author document. This is
// an explicit save boundary, never part of frame extraction or Play snapshots.
void PrepareSceneAssetReferencesForSave(const Scene &scene);
} // namespace infernux
