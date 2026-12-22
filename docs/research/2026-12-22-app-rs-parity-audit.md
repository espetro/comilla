# app-rs parity audit - Swift app vs GPUI port

Date: 2026-12-22. Scope: every file in `Sources/Comilla/` (17 Swift files) compared line-by-line against its `app-rs/` equivalent, plus the `crates/*` backends they call. Issue #8 asked for a systematic behavior diff; milestone tasks had verified features one at a time, not the whole surface.

Method: read both sides, cite `file:line` on each claim. "Parity" means same observable behavior; "divergent" means different behavior; "missing" means the Swift behavior has no app-rs counterpart. Known deviations recorded in `docs/decisions.md` are marked **[decided]** and not re-litigated.

## Divergences ranked by user impact

### High - a user would notice a broken or unsafe behavior

1. **No dictation watchdog.** `Dictation.watchCamera` cancels the dictation when the camera produces no frame for >4 s, no face is tracked for >12 s, or 120 s elapse, on a 500 ms tick (`Sources/Comilla/Dictation.swift:435-454`). app-rs `state.rs::tick` (`app-rs/src/state.rs:608-644`) has no elapsed-time or stall checks at all; `seconds` only increments a display counter (`app-rs/src/main.rs:452`). `real/capture.rs::next_frame` (`app-rs/src/real/capture.rs:169-203`) returns `None` when the update channel is empty - it never times out - so a frozen camera leaves the app in `Phase::Recording` forever with no `Phase::Problem`. This is the single largest gap.
2. **No sleep/session cancel.** The Swift app observes `NSWorkspace.willSleepNotification`, `screensDidSleepNotification` and `sessionDidResignActiveNotification` and cancels an active dictation (`Sources/Comilla/App.swift:78-83`, handler at `:100-106`). app-rs registers no such observers (`app-rs/src/main.rs`, `app-rs/src/platform/macos.rs` - grep for sleep/wake/session finds only `NSWorkspace` file-activation helpers at `macos.rs:73,88`). Sleeping the Mac mid-dictation leaves app-rs recording a dead camera feed; combined with gap 1 it never recovers.
3. **Secure-input history gate missing.** Swift creates the history log only when `history.enabled && !previewOnly && !IsSecureEventInputEnabled()` (`Dictation.swift:293`) and refuses to save when secure input is on (`Dictation.swift:357`). app-rs gates on `!preview_only && record_enabled` only (`state.rs:590-595`) and `finish_log` has no secure-input check (`state.rs:1010`). Dictating into a secure field (or while secure input is enabled system-wide) is still written to `history.jsonl`. Privacy-relevant: the Swift comment treats this as a hard rule, not a nicety.

### Medium - degraded behavior or data-quality loss

4. **Error taxonomy collapsed.** Swift distinguishes `noMotion` ("No lip movement" / "Face not visible"), `noWords`, `noMatch` ("No clear phrase match") and `tooLong` ("Try a shorter phrase") (`Sources/Comilla/Recognizer.swift:5`, surfaced via `Dictation` problem strings). app-rs maps every empty/failed decode to `Phase::Problem("No words recognized")` (`app-rs/src/state.rs:1446` test asserts exactly this). Users lose the hint about *why* nothing was typed.
5. **Insert-failure kind is lost.** Swift records the first failure as `no_access`, `no_field` or `rejected` via `DictationLog.failed` (`Sources/Comilla/History.swift:225-227`, callers in `Dictation.swift`). app-rs always passes `InsertFailure::Rejected` on the held-words path (`state.rs:811`) and never calls the failure recorder from `write()` (`state.rs:759-815`), so `metrics.json` `insert_failures` in app-rs-written history is a single bucket.
6. **No per-read engine timeout.** Swift kills the `lipread` helper if one read exceeds 20 s (`Sources/Comilla/Recognizer.swift:212-213`). app-rs reads ONNX in-process on a worker thread (`app-rs/src/real/recognizer.rs`); there is no deadline, so a hung inference wedges the recognizer until `cancel()`.
7. **`destination_app` stores the app name, not the bundle identifier.** Swift writes `app?.bundleIdentifier` to history (`Dictation.swift:295`, `:400`) and `History.Entry.destinationApp` is documented "Bundle identifier only" (`Sources/Comilla/History.swift:32`). app-rs writes `frontmost_app_name()` - the localized name - into both the HUD destination and `log.destination_app` (`state.rs:579`, `:592`, `:848-864`). Entries written by the two apps fragment `app_successes` metrics and break the documented contract.
8. **Custom English model is a stored path with no backend.** Swift imports, validates and uses a `.safetensors` file (`Sources/Comilla/ModelFiles.swift`, `ComillaSettings.swift:51,197`). app-rs imports the preference (`swift_prefs.rs:28-32,48`) and shows a picker (`views/settings.rs:196-224`) but the label admits it: "Use a trusted Auto-AVSR Base .safetensors file (ONNX path lands in M1)". Selecting it changes nothing functional.
9. **No manifest-driven model download.** Swift `ModelFiles` downloads models with verification; app-rs ships `StubModelDownloader` by default (`state.rs:200`) and documents hand-copying ONNX weights (`docs/decisions.md`, backends entry decision 5). Deliberate for M1, but it means a fresh app-rs install cannot self-serve models the way the Swift app can.
10. **Accessibility trust prompt missing.** Swift `openSettings(.accessibility)` fires `AXIsProcessTrustedWithOptions` with `AXTrustedCheckOptionPrompt` and polls access for 90 s (`Dictation.swift:528-545`). app-rs `open_privacy_settings` only opens the System Settings pane (`platform/macos.rs:65-71`, called from `views/settings.rs:367,375`). Without the prompt the app may never appear in the Accessibility list, so a new user can be stuck at "Enable typing" with no visible way to grant.

### Low - cosmetic or edge-case

11. **Restore-defaults re-enables disabled shortcuts.** Swift preserves each slot's enabled state (`Dictation.swift:202-211`). app-rs replaces prefs with `ShortcutPref::default_slots()` where both are `enabled: true` (`views/settings.rs:331-345`, `store.rs:62-77`).
12. **Setup guide does not auto-advance on permission grant.** Swift `updateAccess` moves `.camera`/`.typing`/`.repair` steps forward when access is gained (`Dictation.swift:160-172`). app-rs `refresh_access` only updates flags (`state.rs:507-510`); the step advances only via the post-download path (`state.rs:286-289`) or manual completion.
13. **`model_version` string differs.** Swift records `en-default@<app version>` and never the custom file name (`Dictation.swift:339-344`). app-rs records `{lang}-{kind}@gpui` (`state.rs:987-994`) - always the literal `gpui`, not a version. History rows from the two apps are distinguishable, which is arguably useful, but the value carries no version information.
14. **Menu-bar glyph is a hand-drawn approximation.** Swift uses the bundled `ComillaMark` SVG asset (`Sources/Comilla/ComillaMark.swift`); app-rs rasterizes a simplified mark (`docs/decisions.md` sheet-chrome entry). Cosmetic.
15. **`seconds` cadence.** Swift ticks the duration display every 0.5 s (`Dictation.swift:541`); app-rs increments on a ~1 s boundary (`main.rs:452`). Cosmetic.
16. **Spanish has no app-rs model.** `models.languages()` returns English only until an ONNX Spanish export exists (`models.rs`, `state.rs:367-381` returns "Only English has an ONNX model"). Swift ships both. Documented M1 limitation, not a port bug.

## Per-file comparison

### `App.swift` (181 lines) ↔ `app-rs/src/main.rs` + `platform/macos.rs` + `services/tray.rs`

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Activation policy accessory, HUD panel | `App.swift:60-77` | `macos.rs:97-143` | parity - floating level, `CanJoinAllSpaces`/`FullScreenAuxiliary`/`Transient`/`IgnoresCycle`, non-activating, clear/transparent, no shadow, `hidesOnDeactivate=false` |
| HUD position bottom-center +28 of active screen | `App.swift:144-147` | `macos.rs:98-143` (`position_hud_on_active_screen` on every show) | parity |
| HUD auto-dismiss 2 s inserted / 15 s otherwise | `App.swift:148` | `main.rs:512-561` | parity |
| Window close keeps app running, cancels active phase | `App.swift:100-106` | `main.rs:190-199` | parity |
| Reopen shows window | `applicationShouldHandleReopen` `App.swift:92-95` | `main.rs:105` `on_reopen` | parity |
| Sleep/screens-sleep/session-resign cancels dictation | `App.swift:78-83,100-106` | none | **missing** (gap 2) |
| Become-active refreshes access, hides HUD when window visible | `App.swift:84-88` | `main.rs:491` `refresh_access` on activation | partial - HUD hide-on-visible-window not ported (minor) |
| Resign-active surfaces HUD while dictating | `App.swift:90-92` | HUD is always visible while phase active | parity (different mechanism, same result) |
| Tray menu items | `Dashboard.swift:171-202` `ComillaOptions` | `tray.rs:43-64` | parity - same items, accelerators, Preview gated on camera access, recording icon state |

### `Dictation.swift` (547 lines) ↔ `app-rs/src/state.rs` + `real/`

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Phase machine, `phase.active`, waiting/starting/recording/reading/inserted/problem | `Dictation.swift` throughout | `state.rs:20-50`, `Phase` enum | parity |
| `primaryAction` shared by window/tray/tests | `Dictation.swift` `primaryAction` | `state.rs:438-470` | parity - same decision table including `external_app` insert routing |
| Cancel keeps typed words; stop → read → insert | `Dictation.swift` `cancel/stop` | `state.rs` `cancel/stop/complete` | parity |
| Held words + `insertPending`/`revisePending` | `Dictation.swift:380-430` | `state.rs:817-900` | parity - hotkey during holding starts a new dictation in both |
| `enterReview` | `Dictation.swift:423` | none - test-only API in Swift (no callers outside tests); `simulate_pending_review` covers the state | parity (dead code in Swift) |
| Preview-only lifecycle (camera preview without dictation) | `Dictation.swift` `previewOnly` | `state.rs:182,527-535,576` | parity |
| LiveWords partial→final cadence | `Recognizer.swift` `LiveWords` | `live_words.rs` | parity - same agreement/boundary algorithm |
| Per-utterance live insertion | `Dictation.swift` write path | `state.rs:759-815` `write`/`deliver_readings` | parity (supersedes the earlier "insert once at stop" decisions.md note) |
| History gating `enabled && !previewOnly && !secureInput` | `Dictation.swift:293,357` | `state.rs:590-595,1010` | **partial - secure-input check missing** (gap 3) |
| `model_version` never records custom file name | `Dictation.swift:339-344` | `state.rs:987-994` | divergent - `@gpui` literal, no version (gap 13) |
| `destinationApp` = bundle identifier | `Dictation.swift:295,400` | `state.rs:579,592` name instead | **divergent** (gap 7) |
| Watchdog: >4 s camera gap, >12 s face loss, ≥120 s cap | `Dictation.swift:435-454` | none | **missing** (gap 1) |
| Error kinds noMotion/noWords/noMatch/tooLong | `Recognizer.swift:5` + `Dictation` | single "No words recognized" | **divergent** (gap 4) |
| Insert failure kinds no_access/no_field/rejected | `Dictation.swift` + `History.swift:49-53,225-227` | always `Rejected` | **divergent** (gap 5) |
| Destination capture at start, "text field" fallback | `Dictation.swift:289` | `state.rs:576-579` | parity |
| Terminal/no-editable-field handling | `MacIntegration` + `Dictation` | `state.rs:886,895` "Choose an editable field" | parity |
| Seconds display | `Dictation.swift:541` 0.5 s | `main.rs:452` ~1 s | divergent, cosmetic (gap 15) |
| `updateAccess` setup auto-advance | `Dictation.swift:160-172` | `state.rs:507-510` flags only | **partial** (gap 12) |
| `openSettings` AX prompt + 90 s poll | `Dictation.swift:528-545` | `macos.rs:65-71` pane only | **partial** (gap 10) |

### `Dashboard.swift` (544 lines) ↔ `views/dashboard.rs` + `views/hud.rs` + `views/settings.rs` + `views/phrases.rs`

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Dashboard rows: language, phrases, shortcuts+conflicts, settings | `Dashboard.swift` body | `dashboard.rs:675-837` | parity |
| Indicator title/detail branches (destination, draft, "Keep one face in view", access hints) | `Dashboard.swift:463-544` | `hud.rs:41-59` + `state.rs:381+` `status()` | parity - same branch order verified |
| Recording stop button, cancel, Start/Insert/Enable/Open actions | `Dashboard.swift:485-511` | `hud.rs` + `state.rs:438-470` | parity |
| Sheet sticky footers, Lucide icons | n/a (SwiftUI native) | `sheet.rs`, decisions.md 2026-12-22 entry | parity (deliberate restyle, same content) |
| Phrases editor: validation messages, enabled default `enabled || empty` | `Phrases.swift`, `Dashboard.swift` `PhraseEditor` | `store.rs:91-99`, `views/phrases.rs:35` | parity - `PhrasesDraft::open` uses the same `list.enabled || list.lines.is_empty()` default |
| Settings sheet sections | `ComillaSettings.swift` | `views/settings.rs:289-660` | parity - Shortcuts/Permissions/History/Advanced all present; gaps 8, 11 |
| Empty states / problem surfaces | `Dashboard.swift` | `dashboard.rs`, `state.rs:403` | parity |

### `Shortcut.swift` (406 lines) ↔ `services/hotkeys.rs` + `swift_prefs.rs` + `store.rs`

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Carbon keystroke prefs imported read-only from `app.silentprompt.mac` on first launch | `Shortcut.swift` defaults suite | `store.rs:252-273`, `swift_prefs.rs` | parity - same suite, same keys, read-once-then-owned semantics |
| `resolve` fallbacks, legacy `shortcutOff` flag | `Shortcut.swift` | `swift_prefs.rs`, `store.rs` | parity |
| Capture validation: bare letter/number/punct needs a modifier; two slots can't match | `ComillaSettings.swift:325` hint | `settings.rs:325` same hint text, `capture_shortcut` | parity |
| `format_shortcut_label` (⌘ symbol, "Ctrl P" style) | `Shortcut.swift` | `state.rs:162`, `hotkeys.rs` | parity |
| Conflict detection and display | `Shortcut.swift`, `Dashboard` | `state.rs:165-169` `conflict` flag, `dashboard.rs:697` | parity |
| Restore defaults preserves disabled slots | `Dictation.swift:202-211` | `settings.rs:331-345` resets `enabled: true` | **divergent** (gap 11) |

### `MacIntegration.swift` (388 lines) ↔ `crates/insert` (macOS) + `real/inserter.rs`

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Secure-field refusal via `IsSecureEventInputEnabled` | `MacIntegration.swift:72` | `crates/insert/src/macos/trust.rs:19`, `target.rs:85` | parity |
| Caret/selection verification, settle retries `[10,20,50,120] ms` | `MacIntegration.swift:52,161` | `crates/insert` settle loop, `real/inserter.rs` | parity - same delay ladder |
| 50 ms focus-poll loop | `MacIntegration.swift:78` | inserter capture loop | parity |
| Web-editor CGEvent path, whole-value replace rules, terminal detection, PID targeting | `MacIntegration.swift` | `crates/insert` + `real/inserter.rs` | parity - verified during M2 wiring |

### `History.swift` (244 lines) ↔ `history.rs` (580 lines)

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Append-only `history.jsonl`, last line per `id` wins, skip truncated line | `History.swift:97-114` | `history.rs` `entries()` | parity |
| Entry schema (`model_version`, `draft_text`, `final_text`, `destination_app`, `latency_ms`, `insert_ok`, corrections) | `History.swift:19-47` | `history.rs` `Entry` | parity - same snake_case keys |
| `metrics.json` counters (dictations/drafts/finals/insert_failures/app_successes) | `History.swift:55-67,116-131` | `history.rs` | parity |
| Opt-in gates; `inserted()` never resurrects a deleted id; `reset()` deletes + forgets profile | `History.swift:122-166` | `history.rs`, `store.rs` `reset_history` | parity |
| File perms 0600 on create | `History.swift:176-179` | `history.rs` | parity |
| `DictationLog` draft/final/first-failure/latency semantics | `History.swift:196-243` | `history.rs` `DictationLog` | parity - except failure kind never populated (gap 5) and `destination_app` value (gap 7) |

### `Personalization.swift` (318 lines) ↔ `personalization.rs` (657 lines)

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| Profile v1 schema, `profile_version` gate decodes unknown shapes as empty | `Personalization.swift:9-53` | `personalization.rs` | parity |
| Build rules: corrections + frequent words/n-grams + used saved phrases | `Personalization.swift:60+` | `personalization.rs` | parity |
| `mayLearn = enabled && learns`; profile deleted when permission lost | `Personalization.swift:70-83,164-166` | `state.rs:968-980`, `history.rs` | parity - turning record off also clears learn (`state.rs:970`) |
| Bonus vector → decoder | `Dictation`/`Recognizer` `bonus:` | `state.rs:996-1010` `decode_bonus` | parity - fusion weight provisional per decisions.md M1.2 |

### `HistoryExport.swift` (302 lines) ↔ `export.rs` (427 lines)

Parity, verified earlier and re-confirmed: identical bundle contract (`Comilla Dataset/` folder, `manifest.json`, `entries.jsonl`, `labels/train.csv`), same error strings, 0600/0700 perms, refuses when history off, existing destination left alone, empty history still writes a bundle.

### `Recognizer.swift` (242 lines) ↔ `real/recognizer.rs` + `crates/decode`

| Behavior | Swift | app-rs | Status |
|---|---|---|---|
| One decode session per dictation; helper process vs worker thread | `Recognizer.swift` `Session` | `real/recognizer.rs` `ThreadedRecognizer` | parity (architecture differs by design - in-process ONNX) |
| `prepare` warms the engine at launch | `Recognizer.swift:27-31`, `App.swift:54` | `state.rs:210,234,314` | parity |
| Phrase mode + personalization bonus headers | `Recognizer.swift:150-180` | `real/recognizer.rs` `start_stream` | parity - different transport, same decode inputs |
| LiveWords draft/final windows | `Recognizer.swift` `LiveWords` | `live_words.rs` | parity |
| 20 s per-read timeout kills hung helper | `Recognizer.swift:212-213` | none | **missing** (gap 6) |

### `MouthTracker.swift` (241 lines) ↔ `crates/capture` (`landmarks.rs`, `geometry.rs`, `video.rs`)

Deliberate deviation **[decided]**: Vision face landmarks → MediaPipe BlazeFace ONNX (decisions.md M2.3; openness thresholds recalibrated). Ported faithfully: 88×88 grayscale crop, similarity transform onto the 20-words mean-face reference, 0.24 s anchor-smoothing window, 0.5 s max gap, openness = inner-lip extent / mouth width, unmirrored upright output. `Face::anchors` adds a few guards not in Swift (stricter nil cases) - noted, not flagged.

### `Camera.swift` (143 lines) ↔ `crates/capture` `camera.rs` (+ `camera_nokhwa.rs` Win/Linux)

Parity: 720p preset, full-range 4:2:0 preferred (`420v`/`420f`/`32BGRA`), unmirrored, no rotation, `alwaysDiscardsLateVideoFrames` ↔ bounded `sync_channel(1)` + `try_send` drop-late, generation counter, serial delivery queue, stop waits for queue drain. Windows/Linux path via nokhwa with MJPEG decode (`mjpeg.rs`, zune-jpeg) - **[decided]** per PR #75.

### `Recording.swift` (131 lines) ↔ `real/segment.rs` + `crates/capture/resample.rs`

Parity, verified constant-by-constant: START 0.043, SUSTAIN 0.030, MAX_GAP 0.32, pause 15 frames (24 in phrase mode), phrase-mode split at `last_motion > 250`, min-openness cut in 190...205, `hasUpdate` cadence `(20...190)` count/10 vs lastRead/10 and `lastMotion > lastRead + 3`, `finish()` truncates to `lastMotion + 4`. The 25 fps nearest-slot resampling moved from `Recording.append` into `crates/capture/resample.rs` (`STEP 0.04`, `MAX_GAP 0.32`, same bridge rule) - the segmenter consumes already-resampled frames, so the math is identical.

### `Phrases.swift` (80 lines) ↔ `store.rs` `PhraseList` + `views/phrases.rs`

Parity: `from_text`, `validate` (50 max, 160 chars, normalized-duplicate, numbers spelled out, per-language alphabet), `enabled && !lines.is_empty()`, header/token matching ported to the in-process decoder.

### `ModelFiles.swift` (194 lines) ↔ `models.rs` (353 lines) + `swift_prefs.rs`

Partial: installed-model discovery and the English/Spanish vocabulary txt pairing are ported (`models.rs:110,217`); custom-model prefs import read-only (`swift_prefs.rs:28-32,48`). Gaps: no download/verify pipeline (gap 9), custom `.safetensors` stored but unusable (gap 8), and the custom picker is language-conditional in app-rs vs English-only in Swift (`settings.rs:179-180` vs `ComillaSettings.swift:178`) - cosmetic since only English exists anyway.

### `ModelSetup.swift` (90 lines) ↔ `views/model_setup.rs` (175 lines)

Parity: title/detail/action strings, progress %, terms link, Enter/Escape keys. The download itself is a stub that writes placeholder files (`state.rs:282` `install_stub`) - deliberate until the ONNX manifest exists (gap 9).

### `SetupGuide.swift` (250 lines) ↔ `views/setup.rs` (588 lines) + `main.rs` practice reveal

Parity: all five steps (camera/typing/repair/practice), titles, details, action titles, supplement text, footer branch logic, practice word-by-word reveal (`main.rs:458+`). Gap: no auto-advance when permission is granted mid-guide (gap 12).

### `ComillaSettings.swift` (~200 lines) ↔ `views/settings.rs` (~660 lines)

Parity: shortcut record/restore with the same validation hint, Camera…/Accessibility… permission buttons, Record history / Learn from history toggles (learn force-off when record off - `state.rs:968-980` mirrors `History.swift` `mayLearn`), Export dataset… with the same explainer copy, Reset… with confirm, custom-model picker, Done. Gaps: 8, 10, 11.

### `LipreadProtocol.swift` ↔ no equivalent (by design)

The CMLP v2 pipe protocol (`magic`, version, frame prefixes, draft high-bit, `maxFrames 400`, 64 KiB stderr ring) exists only to talk to the `lipread` helper process. app-rs decodes in-process; the equivalent surface is the `--transcribe` CLI path, verified earlier. Not a gap.

### `ComillaMark.swift` (29 lines) ↔ app-rs icon assets

Cosmetic divergence (gap 14): template menu icon + record badge semantics preserved; the glyph itself is a simplified redraw, not the bundled SVG.

## Deliberate deviations (already in `docs/decisions.md`, not gaps)

- Vision → MediaPipe face landmarks; openness thresholds recalibrated (M2.3 open).
- `lipread` helper pipe → in-process ONNX Runtime (`crates/ort-env`); CTC-only decode vs hybrid (M1.2/M1.4).
- Preview: 40 ms pump, 320 ms hold timed in app-rs, mouth-crop preview, next `Processor` preloaded.
- LiveWords late-partial application rule.
- English-only ONNX models; weights research-only, hand-copied (no download, no bundling).
- Windows/Linux real backends via nokhwa/AT-SPI/UIA; MJPEG decode via zune-jpeg.
- Personalization bonus fusion weight provisional pending M4.3 measurement.
- Windows/Linux history store stubs where the platform lacks an equivalent (per-platform entries).

## Recommended follow-ups (not in this PR - read-only audit)

1. Port the watchdog: a tick-side check on last-frame age, last-face age and elapsed seconds, ending in the same `Phase::Problem` strings Swift uses. Highest value - it converts three silent failure modes into visible ones.
2. Observe `NSWorkspace` sleep/screens-sleep/session-resign on macOS and cancel active dictation, matching `App.swift:78-106`.
3. Gate history writes on `IsSecureEventInputEnabled()` at both the log-creation and save points (`state.rs:590`, `finish_log`).
4. Surface the Swift error taxonomy through `Recognizer`/`state.rs` instead of the single "No words recognized".
5. Record insert-failure kinds (`no_access`/`no_field`/`rejected`) and `bundleIdentifier` (not localized name) in `destination_app`.
6. Add a per-read deadline in `real/recognizer.rs` and the AX trust prompt + access poll in `open_privacy_settings`.
