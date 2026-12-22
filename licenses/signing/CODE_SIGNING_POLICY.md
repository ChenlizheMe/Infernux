# Code signing policy

SignPath Foundation has issued the production certificate for Infernux. Official Windows releases can use it to sign Infernux Hub.exe, the Hub installer and InfernuxPlayer.dll in the official Windows platform plugin. Check the release notes for each build and verify the digital signature in Windows file properties. Previous downloads retain their original signatures or unsigned status.

This policy applies to official Infernux release artifacts published from the
[`ChenlizheMe/Infernux`](https://github.com/ChenlizheMe/Infernux) repository.
The editor embeds the game icon into an unsigned project EXE. The separate InfernuxPlayer.dll retains its original signature. That signature covers only the Player runtime DLL. It does not certify the game publisher, scripts, assets, mods, dependencies, community plugins or downstream builds.

**Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).**

## Team roles

- Committers and reviewers: [Lizhe Chen (`@ChenlizheMe`)](https://github.com/ChenlizheMe)
- Approvers: [Lizhe Chen (`@ChenlizheMe`)](https://github.com/ChenlizheMe)

Changes submitted by people without commit access require maintainer review
before they are merged. Signing approval is a separate, manual action performed
for each release request in SignPath.

## What may be signed

Only official Infernux Hub executables, installers and Player runtime DLLs built from this repository by
the linked, origin-verifiable GitHub Actions build may receive the release
signature. Build definitions are versioned alongside the source. Release
artifacts must identify the product as Infernux. The Hub and its installer use the Hub product version. The Player DLL uses the engine product version.

Dependencies from upstream open-source projects may be distributed with an
Infernux package, but they are not re-signed as if they were produced by the
Infernux project. Test signatures are not published as trusted release
signatures.

## Network and privacy disclosure

The engine and editor do not upload project files, scenes, scripts, assets, or
gameplay content to Infernux services by default.

Automatic update checks are enabled by default and can be disabled in Hub settings.
Existing disabled preferences are preserved. When checks are enabled, the
installed InfernuxHub requests the public Hub update catalog and release notices
from `infernux-engine.com` at startup. A manual update check requests the catalog.
If the catalog cannot be reached, Hub may request the same document from
`raw.githubusercontent.com`. Installing a Hub update requires confirmation.
The Hub requests public release metadata from PyPI and GitHub when the user
opens the engine installation workflow. These services
receive ordinary HTTPS request metadata, such as the client's IP address, user
agent, and requested URL; no project content is included. Their handling of
that metadata is governed by the [GitHub Privacy Statement](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)
and the [PyPI privacy notice](https://policies.python.org/pypi.org/Privacy-Notice/).

Downloads of engines, build support, and plugins occur only after the user
chooses the corresponding install or update operation. Opening online
documentation, community links, or release pages contacts the selected site.
Network-capable plugins, MCP connections, exported games, and other third-party
software operate under their own configuration and privacy policies.

## Installation and removal

Installing InfernuxHub is an explicit user action. The installer creates the
application files and a per-user uninstall entry; the Hub creates managed engine
and build-support data only when the user installs those items. On Windows,
remove InfernuxHub through **Settings > Apps > Installed apps**. The Hub can also
be started with `--uninstall` on Windows or Linux. Uninstalling the Hub preserves
projects and shared project records.

## Reporting concerns

Report suspected abuse of an Infernux signature or a policy violation to
[`chenlizheme@outlook.com`](mailto:chenlizheme@outlook.com). Security-sensitive
reports may use the repository's
[private vulnerability reporting](https://github.com/ChenlizheMe/Infernux/security/advisories/new).
Reports concerning a SignPath Foundation certificate may also be sent to
[`support@signpath.io`](mailto:support@signpath.io).

Last updated: 2026-12-19.
