#pragma once

#include <string_view>
#include <vector>

namespace infernux
{

struct WindowPresentationPolicy
{
    bool focusable = true;
    bool activateWhenShown = true;
    bool revealAfterFirstPresentation = false;
    bool activateAfterFirstPresentation = false;
    bool showBeforeSurface = false;
    bool syncInitialMaximize = true;
    bool createMaximized = false;
};

enum class WindowVisibility
{
    Visible,
    Occluded,
    Minimized,
};

/// Occlusion is only a desktop-compositor visibility hint. The swapchain is
/// still valid and off-screen render targets (including MCP captures) must
/// keep advancing. Only an actual minimize, mobile background transition, or
/// pending native-surface replacement suspends presentation.
inline constexpr bool ShouldSuspendWindowRendering(WindowVisibility visibility, bool applicationInBackground,
                                                   bool surfaceRecreationPending) noexcept
{
    return visibility == WindowVisibility::Minimized || applicationInBackground || surfaceRecreationPending;
}

/// Android emits an initial pixel-size event after the Vulkan surface already
/// exists. Rebinding that unchanged surface destroys and rebuilds the complete
/// swapchain during startup. A foreground pixel event is a presentation
/// boundary only when its native pixel extent actually changed; background
/// SurfaceView replacement is handled by the application lifecycle boundary.
inline constexpr bool ShouldRecreateAndroidSurfaceForPixelExtent(bool hasCreatedSurface, int surfaceWidth,
                                                                 int surfaceHeight, int eventWidth,
                                                                 int eventHeight) noexcept
{
    return hasCreatedSurface && eventWidth > 0 && eventHeight > 0 &&
           (surfaceWidth <= 0 || surfaceHeight <= 0 || eventWidth != surfaceWidth || eventHeight != surfaceHeight);
}

inline WindowPresentationPolicy ResolveWindowPresentationPolicy(bool playerMode, bool hasPlayerControlChannel,
                                                                std::string_view videoDriver)
{
    WindowPresentationPolicy policy;
    // Win32 can publish the maximized client extent as part of native-window
    // creation. This keeps the first Vulkan surface, ImGui display size, and
    // visible client area on one geometry. Maximizing a hidden 1600x900
    // window afterwards otherwise leaves a real interval where renderer and
    // docking state are authored against the provisional extent.
    policy.createMaximized = !playerMode && videoDriver == "windows";
    // SDL's X11 show path waits synchronously for the window manager while it
    // also requests activation.  A normal focusable editor launched from an
    // existing desktop session can therefore block forever in XIfEvent.  Map
    // the window without the activation request; the compositor and the user
    // can still focus it normally after the map completes.
    if (videoDriver == "x11") {
        policy.activateWhenShown = false;
        policy.syncInitialMaximize = false;
    }
    // A packaged Win32 Player stays hidden until Vulkan has presented one
    // complete startup frame. Revealing the HWND earlier lets the compositor
    // expose its unpainted black client area. Normal Players activate only at
    // this boundary; validation-controlled Players remain in the background.
    if (playerMode && videoDriver == "windows") {
        policy.activateWhenShown = false;
        policy.revealAfterFirstPresentation = true;
        policy.activateAfterFirstPresentation = !hasPlayerControlChannel;
    }
    if (videoDriver == "x11")
        policy.showBeforeSurface = true;

    if (!hasPlayerControlChannel)
        return policy;

    policy.activateAfterFirstPresentation = false;

    // A validation channel is an input source, not a different desktop-window
    // type. Windows and X11 Players must remain ordinary focusable toplevels
    // so the taskbar, Alt+Tab, close commands, and user inspection keep their
    // normal OS semantics. Wayland automation retains its non-focusable path
    // because activation is compositor mediated there.
    policy.focusable = videoDriver != "wayland";
    policy.activateWhenShown = false;
    // Wayland does not assign an xdg-surface size until the toplevel is mapped
    // and configured. X11 must also map before hidden-window maximize/surface
    // setup, otherwise a later SDL_ShowWindow can wait for a second MapNotify
    // that the window manager will never emit.
    policy.showBeforeSurface = videoDriver == "wayland" || videoDriver == "x11";
    return policy;
}

} // namespace infernux
