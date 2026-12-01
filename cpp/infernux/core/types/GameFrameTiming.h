#pragma once

namespace infernux
{

struct GameFramePacing
{
    float framesPerSecond = 0;
    bool verticalSync = false;
};

struct GameFrameInterval
{
    double workSeconds = 0;
    double pacingSeconds = 0;
    double vsyncWaitTotalSeconds = 0;
    bool verticalSync = false;
};

} // namespace infernux
