// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

struct TreeActivity
{
    Atomic<uint> wakeParent;
    Atomic<uint> islandParent;
    Atomic<uint> wakeAge;
    Atomic<uint> quietAge;
    Atomic<uint> proximityPeer;
    Atomic<uint> deferredSleeper;
};
