# comilla-insert

Platform text insertion for Comilla. Swift `TextTarget` in `Sources/Comilla/MacIntegration.swift` is the spec.

This crate is standalone (`[workspace]` in its own `Cargo.toml`) until the GPUI app crate exists.

## Trait contract

`TextInserter` captures the focused field, then `InsertTarget::insert` writes one chunk.

1. Check Accessibility (or the platform equivalent) with `access()`. This query does not prompt.
1. `capture` / `capture_in_pid` takes the focused editable element. WebKit gets one 50 ms retry if the first focus request is empty.
1. `insert(text)` writes into that same field only. Selected text is replaced. At a caret, word spacing is added.
1. After a selected-text write, the caret is verified. The settle loop is 0 ms then 10/20/50/120 ms.
1. Plain `AXTextField` values that reject `AXSelectedText` fall back to a whole-value replace. Text areas do not, so rich text is not wiped.
1. Failures return `InsertOutcome::Pending(reason)`. The caller keeps the words. The inserter does not follow a change of focus.
1. Secure fields and secure keyboard input are refused. Control characters, including Return, are refused. The clipboard is never used.

`InsertFailure` strings:

| Variant | `as_str` | `as_history_str` (PR #26 `History.InsertFailure`) |
| --- | --- | --- |
| `NoAccess` | `no_access` | `no_access` |
| `NoField` | `no_field` | `no_field` |
| `Rejected` | `rejected` | `rejected` |
| `RejectedSecure` | `rejected_secure` | `rejected` |

Swift `Dictation.insertFailure(hadField:)` records a secure capture as `no_field` because `TextTarget.capture` returns nil. This crate keeps `RejectedSecure` distinct. `history_failure(trusted, had_field)` reproduces the Swift mapping when a caller only has that coarse information.

## Platform matrix

| Platform | Status | Backend |
| --- | --- | --- |
| macOS | Done in this crate | `AXUIElement` via `accessibility-sys`, web editors via `CGEvent` Unicode to pid |
| Windows | Implemented, **never run on Windows** | `WindowsInserter`: UI Automation to read, `SendInput` to type |
| Linux | Implemented, **never run on Linux** | `AtSpiInserter`: AT-SPI over D-Bus to read and write, synthetic keys on X11 |

Other targets compile a stub that returns `NoAccess`. `cargo test` covers the platform-neutral logic, including the Windows and Linux policies, without TCC, Windows or a session bus.

## Windows (UI Automation)

`src/windows/` only makes COM and Win32 calls. The decisions are in `src/uia.rs`, which presents a UIA element as the `TextElement` that `TextTarget` already drives, so capture retry, secure refusal, focus and caret checks, settle and fallback are shared with macOS.

UIA has no insert-at-caret call (`TextPattern` reads and selects, `ValuePattern::SetValue` replaces everything), so:

- A chunk is typed as Unicode `SendInput` events with virtual key 0, then verified from the `TextPattern` text and selection. Line and paragraph separators are refused along with control characters. Nothing is typed while Ctrl, Alt or Win is held.
- `SetValue` is the fallback when typing is refused, and only for a single-line `Edit` control outside Chrome and Firefox whose value equals its text.
- An element is captured only if something says it is writable: `ValuePattern.IsReadOnly` or the `IsReadOnly` text attribute is false. A read-only web page is a focusable document too, and typing into it would fire shortcuts.
- `IsPassword` true or unreadable means refused, and the value is never read.
- Terminals are recognised by class name (`TermControl`, `ConsoleWindowClass`, `xterm-helper-textarea`), typed into without verification and never replaced.
- The legacy `IAccessible` pattern is not used: it offers only a whole-value write, which `ValuePattern` and typing already cover.

The crate uses `uiautomation` 0.25.3 (safe wrappers over the `windows` crate) for UIA and `windows` directly for `SendInput` and the foreground window.

Known limits:

- A process cannot reach a window of higher integrity, such as an elevated app. Windows does not report that `SendInput` was blocked, so a terminal there would look like a success.
- There is no equivalent of secure keyboard input. A password prompt inside a terminal cannot be detected.
- A field with no `TextPattern` has no readable caret, so it takes one chunk per capture.
- UIA calls use the system default timeouts, so a hung app can block a call for several seconds.

### Manual test checklist

None of this has been run. On a real Windows 10 and 11 machine, for each target check capture, two consecutive chunks, insertion in the middle of text, replacing a selection, and that focus moving away leaves the words pending.

- [ ] Notepad (classic and Windows 11), WordPad or Word
- [ ] A WPF and a Win32 single-line text box, including the `SetValue` fallback (hold Ctrl while a chunk arrives)
- [ ] Chrome, Edge and Firefox: `<input>`, `<textarea>`, `contenteditable`, an empty field with a placeholder
- [ ] A web page with no field focused: capture must fail
- [ ] VS Code editor and its integrated terminal (with and without screen reader mode), an Electron chat box
- [ ] Windows Terminal, `conhost`, and whether their class names are what the code expects
- [ ] Password boxes in Win32, WPF, UWP, Chrome and Firefox: refused, nothing typed
- [ ] A UWP app, an elevated app, the UAC prompt
- [ ] An IME active (Japanese, Chinese), and a non-US keyboard layout
- [ ] Push-to-talk with a modifier hotkey held

## Linux (AT-SPI)

`src/linux/` only makes D-Bus calls. The decisions are in `src/atspi_policy.rs`, which presents an AT-SPI element as a `TextElement`, the same way the Windows module does. AT-SPI counts offsets in characters, so they are converted to and from UTF-16 there.

- AT-SPI has no query for the focused element. The inserter walks the applications on the accessibility bus, searches each active window for the focused element and gives up if two windows both have one. The last result is checked first, so the walk is not repeated before every write. A search stops after 3000 nodes per window or 2 seconds in total, and each call times out after 500 ms.
- A chunk is written with `EditableText.InsertText` at the caret. A selection is deleted after the insert, so a refused insert leaves the field unchanged. The caret is then moved, because GTK does not move it.
- Fields without `EditableText` (expected for terminals and Chromium) get the registry's `GenerateKeyboardEvent`. That synthesizes through X11, so it is only used when `DISPLAY` is set and the session is not Wayland. On Wayland those fields are refused.
- `SetTextContents` is the fallback when a write is refused, only for single-line fields outside browsers and Electron. AT-SPI's `Value` interface is numeric and is not used.
- An element is captured only with the `Editable` state (terminals excepted) and without `ReadOnly`.
- The password role, an unreadable role and text made only of `•`, `●` or `*` are refused. The last rule catches hidden GTK entries that do not report the password role.

The crate uses `atspi` 0.29.0 (Apache-2.0 OR MIT, maintained by the Odilia project) with `zbus`. 0.30.0 exists; 0.29.0 is what `app-rs/Cargo.lock` already had.

Known limits:

- A hidden GTK4 entry that does not declare a password purpose looks like an ordinary empty field, so the first chunk would be typed into it. It is refused once it holds mask characters.
- There is no equivalent of secure keyboard input. A password prompt in a terminal cannot be detected.
- The registry reports success even when X11 cannot synthesize a character, and it cannot report held modifiers. A terminal is not verified, so it would look like a success there.
- Apps that are not on the accessibility bus are invisible. Qt and Chromium may need accessibility switched on (`org.a11y.Status` `IsEnabled`, `QT_LINUX_ACCESSIBILITY_ALWAYS_ON=1`, `--force-renderer-accessibility`). The crate does not change these settings.
- The calls block. Do not call the inserter from inside an async runtime.

### Manual test checklist

None of this has been run. On both an X11 and a Wayland session, for each target check capture, two consecutive chunks, insertion in the middle of text with non-ASCII characters before the caret, replacing a selection, and that focus moving away leaves the words pending.

- [ ] GTK3 and GTK4 single-line entries and text views (gedit, GNOME Text Editor)
- [ ] Qt 5 and Qt 6 line edits and text edits (Kate, a KDE dialog)
- [ ] Firefox and Chromium: `<input>`, `<textarea>`, `contenteditable`, a page with no field focused
- [ ] An Electron app and VS Code, including its integrated terminal
- [ ] GNOME Terminal, Konsole and a terminal that is not on the bus
- [ ] Password fields in GTK3, GTK4 (including a hidden `GtkEntry` with no password purpose), Qt and both browsers: refused, nothing typed
- [ ] An accented character and an emoji through the key event path, and a non-US keyboard layout
- [ ] An IME active

## TCC / permission notes

macOS Accessibility is a TCC permission. `AXIsProcessTrusted()` reports the current bit and does not prompt. `AXIsProcessTrustedWithOptions` can prompt; this crate does not call it. The app owns the setup UI.

`CGPreflightPostEventAccess` gates the web-editor CGEvent path. Input Monitoring is a separate permission. Missing it fails that path; it does not fall through to a second write.

`IsSecureEventInputEnabled` refuses insertion while a password field or similar is capturing keys.

Permission prompts cannot be automated. A live test that types into another app needs an unlocked desktop, Accessibility granted to the test runner, and a disposable field. That is a coordinator manual gate, not `cargo test`.

Opt-in live check, same idea as the Swift suite:

```sh
COMILLA_AX_TESTS=1 cargo test -p comilla-insert -- --ignored
```

There is no ignored live AX test in this crate yet. The Swift suite (`COMILLA_AX_TESTS=1 swift test`) remains the live gate against a scratch field. `cargo test` covers role classification, caret math, spacing, web-event splitting, the settle state machine, and the fake-element insert paths without TCC.

`macos::is_process_trusted`, `secure_input_enabled`, and `post_event_access` are called from unit tests so the FFI links. They do not prompt.

## Parity checklist vs `MacIntegration.swift`

Covered by `cargo test` (fake element, no TCC):

- Capture retry when the first focus request is empty
- Secure field by role or subrole, and secure input
- Selected-text insert, selection replace, consecutive chunks, mid-field spacing
- Whole-value fallback on plain fields; no fallback on text areas or terminals
- Caret verify, delayed editor apply, write that lands in the wrong place, late apply after failure
- Concealed value (caret only), focus change, moved caret, empty text, control characters
- xterm helper textarea: selected-text only, hidden caret may reset
- Web-event Unicode splitting (20 UTF-16 units, 1 for xterm, no half-character)

Live macOS (coordinator):

- `AXIsProcessTrusted` mapping to `no_access`
- Real `AXUIElement` insert into a scratch `NSTextField`, including a secure field refusal
- Chromium / Electron `AXManualAccessibility` and CGEvent path
- Frontmost-pid check so a menu click does not type into Comilla

Known divergences:

- `insert` returns `InsertOutcome` instead of `Bool`. The pending reason is structured.
- Capture of a secure field is `RejectedSecure`, not nil.
- Rust `insert` is synchronous. Settle waits with `thread::sleep` (inject a `Clock` in tests). Swift uses `Task.sleep` so the main actor stays free during settle.
- Grapheme clusters vs Unicode scalars: spacing and web splits iterate Rust `char`. The Swift tests use composed BMP characters and single-scalar emoji, which match.
- Format characters (Unicode Cf) are not treated as control characters. Swift `CharacterSet.controlCharacters` includes some of those. Cc controls used in the tests (`\n`, `\r`, `\t`, ESC) are refused.

## Tests

```sh
cd crates/insert
CARGO_TARGET_DIR=/Volumes/Sandisk/agents/cache/cargo/comilla-insert cargo test
```

If that volume is missing, omit `CARGO_TARGET_DIR`.
