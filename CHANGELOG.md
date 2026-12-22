# Changelog

## Unreleased

- Add an opt-in dictation history with local counts in **Settings…**. It is off by default, holds no video and has a **Reset…** button.

## [0.4.0](https://github.com/IgnacioNavarro/comilla/releases/tag/v0.4.0) · Build 6 · 2026-12-21

- Start or stop dictation from the menu bar. Insert pending words in the selected field. Open saved phrases, setup and settings from the same menu.
- Install English in one click. Check progress as Comilla downloads, verifies and prepares the model.
- Choose a compatible English SafeTensors file in **Settings… → Advanced**. Return to the default without a new download.
- Keep the English weights separate from the public installer. See the [model terms](docs/models.md).

**Upgrade from 0.3.0.** Save any pending words. Quit Comilla and drag the new copy to the same Applications folder. Comilla reuses your installed English model. If direct typing stops, [reconnect this copy](docs/guide.md#the-switch-is-on-but-typing-is-off).

## [0.3.0](https://github.com/IgnacioNavarro/comilla/releases/tag/v0.3.0) · Build 5 · 2026-12-19

- Renamed Silent Prompt to Comilla. Added the smiling quotation marks to the app and menu bar. Kept the bundle identifier so upgrades can reuse preferences.
- Added a first-run guide for the camera, direct typing and practice. Added recovery steps for stale Accessibility permissions.
- Added a local installer that verifies downloads, builds the app and backs up the old copy.
- Added an English-only disk image with a drag-to-Applications window and a one-time download. The native MLX helper prepares the verified files on the Mac.
- Signed the app and disk image with Developer ID. Both carry an Apple notarization ticket.
- Moved Spanish to a separate source beta. The default source build now uses English only.
- Added English and Spanish setup instructions, a test guide and source release checks.

**Upgrade note.** Quit the old app. Use the same Applications folder or run `Scripts/install.sh` for a source update. After the update, macOS may ask for permissions again. [Reconnect the current copy](docs/guide.md#the-switch-is-on-but-typing-is-off).

**Known limits.** Free dictation can produce incorrect words. Some editors do not support direct insertion. The Spanish beta host can limit downloads. See [recognition results](docs/evaluation.md) and [model terms](docs/models.md).
