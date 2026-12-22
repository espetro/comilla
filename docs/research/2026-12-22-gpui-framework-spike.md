# M2.0 Spike: Native GPUI + `gpui-kit` vs `remorses/gpuix`

- **Date:** 2026-12-22
- **Issue:** [espetro/comilla#7](https://github.com/espetro/comilla/issues/7)
- **Status:** Complete (awaiting coordinator verdict in `docs/decisions.md`)
- **Host:** macOS arm64 · `rustc 1.100.1` · `cargo 1.100.1` · `node v26.14.0` · `bun 1.3.14`
- **Scaffolds (uncommitted, in `/tmp`):** `/tmp/comilla-gpui-spike/native/` and `/tmp/comilla-gpui-spike/gpuix/`
- **UI baseline:** doop canvas `c_14e742cb7af30b23` (11 frames backed up to `/tmp/comilla-gpui-spike/ui-ref/`)

> **Recommendation: Native Rust GPUI + `gpui-kit` (`1.1.0`) — High confidence.**
>
> Comilla is a native menu-bar utility (`LSUIElement=true`) that must own in-process ONNX Runtime inference, camera capture + 88×88@25fps mouth-crop preprocessing, a global push-to-talk hotkey, a borderless non-activating floating HUD panel across Spaces/fullscreen, and Accessibility/UIA/AT-SPI text insertion. `gpuix` accelerates initial layout tweaks (`bun --hot`), but its standalone Bun compile failed at runtime on macOS arm64 (`Cannot find native binding`), PR #141 (tray) is unmerged, it has no global-hotkey or `NSPanel`-level HUD API, it ships no Intel macOS binding, and it adds a 60+ MB JS runtime on top of a single-maintainer Zed fork while still requiring Rust native addons for every Comilla OS surface.

---

## 1. Comparison Matrix

| Criterion | Native Rust GPUI + `gpui-kit` (`1.1.0`) | `remorses/gpuix` (`@gpuix/react@0.11.0`) |
|---|---|---|
| **Upstream / version** | `zed-industries/gpui` (`0.3.0`, Dec 2026) + `longbridge/gpui-kit` (`1.1.0`, Dec 2026, 23.7k★, Apache-2.0) | `remorses/gpuix` (`0.11.0`, Oct 2026, 3.1k★, Apache-2.0, forks `zed`) |
| **Build/run friction (macOS arm64)** | Cold `cargo check`: **143.7 s**; cold debug build: **123.9 s**. Zero dep conflicts on `rustc 1.100.1`. Requires Metal toolchain on Xcode 26 (`xcodebuild -downloadComponent MetalToolchain`). | `bun install`: **1.12 s**; `tsc --noEmit`: **3.23 s**. Dev launch (`bun app.tsx`) works out of the box. **Standalone `bun build --compile` failed at runtime** (see §2.2). |
| **Hot reload / iteration speed** | Incremental `cargo check`: **1.57 s**. Incremental 1-line debug rebuild: **16.18 s**. `gpui-kit` ships an optional `hot-reload` feature (Subsecond via `dx serve`, not tested — `dx` not installed). | Fastest UI loop: `bun --hot app.tsx` remounts React on save inside the same window without recreating it. |
| **11-frame component coverage** | **Strong.** `gpui-kit` ships 75+ styled components (see §3): `switch`, `button`, `dialog`, `sheet`, `popover`, `menu`/`native_menu`, `input`, `textarea`/editor, `collapsible`/`accordion`, `radio`, `progress`/`spinner`, `tooltip`, `kbd`, `status_bar`, `notification`. Custom SVG/canvas painting native in GPUI. | **Basic.** Built-ins: `Button`, `Select`, `Combobox`, `Dialog`, `Tooltip`, `AnimatePresence`/`motion`, plus 12 intrinsics (`div`, `text`, `img`, `svg`, `canvas`, `input`, `textarea`, `anchored`, `code`, `diff`, `markdown`, `virtual-list`). No `Switch`, `SegmentedControl`, `Disclosure`/`Accordion`, `RadioGroup`, or `Progress`/`Spinner` out of the box; no canvas/shape painting API (open issue [#82](https://github.com/remorses/gpuix/issues/82)). |
| **Tray / menu-bar extra** | Proven via `tray-icon` (`0.28.0`, 58M dl) or direct `objc2-app-kit` `NSStatusItem` (`limen`, `Cap`, `quiet-md`). `gpui-tray` (`0.3.0`) exists but lags behind `gpui 0.3.0` (pins `gpui-pre 0.3.4` / `gpui 0.2.2`). | **Not on `main`.** [PR #141](https://github.com/remorses/gpuix/pull/141) (`feat(native): tray API and explicit quit mode`, opened 2026-11-26, updated 2026-12-19) is **still open/unmerged**. |
| **Global hotkey** | Proven via `global-hotkey` (`0.11.0`, 10.3M dl; Carbon `RegisterEventHotKey` on macOS, Win32, X11/portal). Used by `Cap` and `limen` (`0.7`). | **None.** No global-shortcut API in `@gpuix/native` (`packages/native/index.d.ts` or `packages/native/src/`). |
| **Borderless floating HUD panel** | Proven via `gpui` window options + `objc2-app-kit` `NSPanel` treatment (`level = .floating`, `collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient, .ignoresCycle]`, `nonactivatingPanel`), matching `App.swift:12-15,69-74`. | **Partial.** `WindowOptions` exposes `transparent`, `titlebarTransparent`, `windowBackground`, `focus: false`, `show: false`, and Linux `layerShell` — **no** `alwaysOnTop`, floating panel level, or `nonactivatingPanel`/Spaces collection behavior. |
| **Native `.app` packaging** | Straightforward ~35-line shell script (`starlink-tray`'s `scripts/bundle-macos.sh`, mirroring Comilla's existing `Scripts/build.sh` + `codesign` + `ditto`), or `cargo-packager` (`0.11.8`). | `cargo-packager` or `examples/compile-chat.ts` wrapping a Bun-compiled binary (**82 MB** `.app` per README) or Hermes-node (**34 MB** `.app` + `.node` sidecar in `Contents/MacOS`). **Blocked locally on Bun 1.3.14** due to dynamic `NAPI-RS` loader (see §2.2). |
| **Shipped artifact size (real releases)** | `starlink-tray` v0.2.4: **16.9 MB** macOS universal `.zip` (44.9 MB Linux x64). `quiet-md` v0.2.16: **23.7 MB** macOS arm64 `.dmg`, **25.9 MB** Win x64 setup `.exe`, **53.0 MB** Linux AppImage. | `gpuix` `@gpuix/react@0.11.0` chat example: **39.2 MB** macOS arm64 `.tar.gz`, **96.6 MB** Win arm64 `.exe`, **110.9 MB** Win x64 `.exe`, **49.7 MB** Linux x64 `.tar.gz`. |
| **Cross-platform (macOS / Win / Linux)** | macOS arm64 + x86_64, Windows x64 + arm64, Linux Wayland + X11. Matches M2.5 cleanly. | `darwin-arm64`, `linux-x64-gnu`, `win32-x64-msvc`, `win32-arm64-msvc`. **No `darwin-x64` (Intel macOS) binding published** (open issue [#135](https://github.com/remorses/gpuix/issues/135)). |
| **Fit with Comilla non-UI subsystems** | **Zero FFI boundary.** `ort` (M1.2), camera + mouth-crop (M2.3), `tray-icon`/`global-hotkey` (M2.2), and `AXUIElement`/UIA/AT-SPI (M2.4) compile into one Rust binary. | **Double stack.** Every OS subsystem still requires Rust code exposed over N-API inside a JS process, plus exact version pinning between `@gpuix/react` and `@gpuix/native`. |
| **Maintenance / bus factor** | **Medium.** GPUI itself is pre-1.0 (`0.3.0`), and apps routinely pin/patch it (`Cap`, `quiet-md`, `markraft`). `gpui-kit` is actively maintained by Longbridge (weekly releases through v1.1.0, Dec 21 2026). | **High.** Single dominant maintainer (`remorses`: 447 commits; next contributor: 27), 64 open issues, tracks its own Zed submodule fork, pre-1.0 (`0.11.0`, exact adapter+native pinning required). |

---

## 2. Scaffold Evidence (Measured on macOS arm64)

Both candidates implemented the `dashboard-idle.html` frame (`402 × 493`, `#faf9f7` window, header, `#ffe885` viewfinder card with dot-grid + mark placeholder + status/hint, interactive Language segmented control, Saved phrases row, interactive `⌃P` / `⌘P` toggles, `"Start dictation"` pill button, privacy footer). Scaffolds live outside the repo under `/tmp/comilla-gpui-spike/`.

### 2.1 Candidate 1 — Native Rust GPUI + `gpui-kit = "1.1.0"`

- **Manifest:** single dependency (`gpui-kit = "1.1.0"`, edition `2024`). Used `gpui_kit::component::switch::Switch` for `⌃P`/`⌘P` toggles and `gpui_kit::assets::Assets`.
- **Compile friction hit:** two minor items on first `cargo check`:
  1. Type inference on `(-24..=24).step_by(2)` required explicit `i32` before `.abs()`.
  2. GPUI `0.3.0` API drift: `cx.open_window(...)` returns `Task<Result<WindowHandle<_>, Error>>`, so `.detach()` replaced `.expect(...)` (worth noting when copying older `gpui 0.2` examples from the web).
- **Measured timings & footprint:**
  - Cold `cargo check` (full dep download + compile): **143.7 s** (`rc=0`)
  - Incremental `cargo check` (after 2-line fix): **1.57 s** (`rc=0`)
  - Cold debug `cargo build` (crates cached): **123.9 s** (`rc=0`)
  - Incremental debug rebuild (1-line string edit): **16.18 s** (`rc=0`)
  - Debug binary size: **123.4 MB** (`target/` dir: **4.0 GB**)
- **Runtime verification:** launched binary, confirmed alive >2.5 s with empty stdout/stderr, and verified via `lsof -p` that Metal was initialized (`AGXMetalG16G_B0.bundle/Contents/Resources/ds.binary.metallib.g16g-b0` and `libMetalMetricsInterpose.dylib` mapped).
- **What did not get tested (time-boxed):** release build size (cited from shipped peers in §1), `hot-reload` via `dx serve`, inline SVG rendering of the Comilla lip mark (`ComillaMark.swift`), and `gpui_kit::driver` automated screenshots.

### 2.2 Candidate 2 — `remorses/gpuix` (`@gpuix/react@0.11.0` + `@gpuix/native@0.11.0`)

- **Manifest:** pinned `@gpuix/react@0.11.0`, `@gpuix/native@0.11.0`, `react@^19.2.4`, `typescript@^5.8.0`.
- **Measured timings & footprint:**
  - `bun install` (11 packages, incl. 24.3 MB `gpuix-native.darwin-arm64.node`): **1.12 s** (`node_modules/`: **78 MB**)
  - `tsc --noEmit`: **3.23 s** (`rc=0`, first try)
  - `bun build --compile app.tsx --outfile dist/comilla-gpuix-spike`: **0.49 s** (144 modules bundled in 96 ms, compiled in 283 ms)
- **Dev runtime verification:** `bun app.tsx` stayed alive >2 s with empty stdout/stderr, and `lsof -p` confirmed it `dlopen`ed `node_modules/@gpuix/native-darwin-arm64/gpuix-native.darwin-arm64.node` (24,293,424 bytes).
- **Standalone packaging blocker (key finding):**
  All three standalone compile paths failed to load the native addon on Bun `1.3.14` + `@gpuix/native@0.11.0`:
  1. `bun build --compile app.tsx --outfile dist/comilla-gpuix-spike` (exact command from `remorses/gpuix` README §4) → exited `rc=1` with:
     ```
     error: Cannot find native binding. npm has a bug related to optional dependencies ...
     ```
  2. Copying `gpuix-native.darwin-arm64.node` next to the compiled binary → same `rc=1` failure. Running from the project root containing `node_modules/` → same `rc=1` failure.
  3. `bun build --compile --minify` and `Bun.build({ compile, minify: true })` (matching `examples/compile-chat.ts`) → both **failed to `dlopen` the addon** (`lsof -p` showed no `.node` loaded), printing:
     ```
     error: Cannot find module '@gpuix/native-darwin-arm64' from '/$bunfs/root/comilla-gpuix-min'
     error: Cannot find module './gpuix-native.darwin-arm64.node' from '/$bunfs/root/comilla-gpuix-min'
     ```
     *(Pitfall: with `--minify`, stderr exceeded the 64 KB pipe buffer dumping minified bundle source, blocking the exiting process so a naive `poll()` made it look alive.)*
  - **Root cause:** `@gpuix/native/index.js` uses `NAPI-RS`'s dynamic `createRequire(import.meta.url)` fallback chain, which Bun `1.3.14` does not statically bundle into `/$bunfs/root/`. Comparing exact binary sizes confirms the 24.3 MB `.node` addon was not embedded:
    - Empty `console.log("hi")` compiled binary: **63,446,114 B** (60.5 MB)
    - `comilla-gpuix-min`: **64,238,690 B** (61.3 MB — only **792 KB** delta)
  - Note: `gpuix` also has a `hermes-node` packaging path (documented as 12 MB runtime + 22 MB `.node` sidecar placed in `Contents/MacOS/`), which avoids Bun's bundler issue at the cost of a second custom JS runtime. We did not spike Hermes within the time-box.
- **Extra friction observed:** `gpuix` has no shape/canvas drawing API yet (open issue #82), so the viewfinder dot grid required ~150 absolute-positioned `<div>`s; every `<text>` requires an explicit `color` (no inheritance from parent).

---

## 3. Component Coverage vs. the 11-Frame Baseline

Frames inspected from `/tmp/comilla-gpui-spike/ui-ref/*.html` and cross-checked against `Sources/Comilla/{App,Dashboard,SetupGuide,ComillaSettings,Phrases}.swift`:

| Frame(s) | Key UI needs | Native GPUI + `gpui-kit` | `remorses/gpuix` |
|---|---|---|---|
| `dashboard-idle`, `dashboard-recording`, `dashboard-typed`, `dashboard-review` (`402×493`) | Header + ellipsis menu, rounded viewfinder card + dot-grid backdrop + live camera frames + Comilla SVG mark, segmented language picker, switch toggles (`⌃P`/`⌘P`), primary pill button, scrollable transcript, spinner | `menu`, `switch`, `spinner`, `scroll`, custom `RenderImage` (camera frame), native `svg()` / canvas path. Segmented control = 20-line styled flex row or `tab` variant. | Custom `Toggle` and segmented control required (no built-ins). Dot-grid needs DOM-like divs or pre-rendered SVG/image. Live frames via `setImagePixels`. |
| `setup-camera`, `setup-practice` (`402×493`) | Backdrop + animated word reveal, keycap illustration, language picker, primary pill, Back/Skip/Done header | Native animation/timer + `kbd`/styled keycaps. | `motion` / `AnimatePresence` is ergonomic here; keycaps custom. |
| `hud-recording`, `hud-waiting` (`350×90`, transparent) | **Borderless, non-activating, always-on-top floating capsule** across all Spaces & fullscreen, circular camera preview, elapsed timer, stop/start/cancel buttons | GPUI transparent window + `objc2-app-kit` `NSPanel` level/collectionBehavior (`Cap`/`App.swift` pattern). | **Gap:** no `alwaysOnTop`, `nonactivatingPanel`, or Spaces `collectionBehavior` in `WindowOptions`. Requires custom native Rust patch. |
| `menubar` (`280×330`) | OS menu-bar status item + native menu (Start dictation, Open Comilla, Saved phrases…, Settings… ⌘,, Setup…, Preview camera, About, Quit ⌘Q) | `tray-icon` or `objc2-app-kit` `NSStatusItem` + `NSMenu` (matches `App.swift:110-200`). | **Gap:** tray PR #141 is open/unmerged; no global hotkey for shortcut hints. |
| `phrases` (`368×420`) | Modal/sheet, multiline text editor with placeholder & validation counter (`3 / 50`), toggle switch, Clear/Cancel/Save buttons | `sheet`/`dialog`, `input`/`textarea`, `switch`, `button` — all built in. | `Dialog`, `textarea`, `Button` built in; toggle custom. |
| `settings` (`380×430`) | Modal/sheet, shortcut switches, permission buttons, collapsible `Advanced` disclosure (`<details>`), radio group (default vs custom `.safetensors`), native file picker, progress spinner | `sheet`/`dialog`, `switch`, `collapsible`/`accordion`, `radio`, `spinner`, GPUI file prompt — all built in. | `Dialog`, `Button`, `PathPromptOptions` built in; disclosure, radio group, switch, spinner custom. |

---

## 4. Ecosystem Precedents (`awesome-gpui`, 401 projects)

Relevant projects cloned from `zed-industries/awesome-gpui` (`projects/*.json`) and checked via GitHub API:

| Project | Relevance to Comilla | Notable pattern learned |
|---|---|---|
| [`vessel-audio/limen`](https://github.com/vessel-audio/limen) | **Closest sibling:** push-to-talk dictation tool for macOS + Linux that inserts text into the focused app. | Uses `gpui-kit = "=0.11.0"`, `global-hotkey = "0.7"`, `enigo = "0.6"`, and raw `objc2` / `objc2-app-kit` (`0.3.2`) for the macOS menu-bar status item because GPUI has no tray API. |
| [`CapSoftware/Cap`](https://github.com/CapSoftware/Cap) (`apps/desktop-gpui`) | Production screen recorder with transparent rounded overlay, tray, global shortcuts, camera preview `RenderImage`. | Pins a patched Zed fork (`wingleeio/zed`, Porter-Duff OVER for transparent rounded windows), `global-hotkey = "0.7.0"`, `tray-icon = "0.21.1"`, custom `packaging/{macos,windows}` + `Entitlements.plist`. |
| [`DFanso/starlink-tray`](https://github.com/DFanso/starlink-tray) | Cross-platform menu-bar utility (`LSUIElement=true`) on `gpui-kit`. | `gpui-kit = "0.11"`, `tray-icon = "0.26"` (`ksni` feature for Linux), `scripts/bundle-macos.sh` builds `.app` + `codesign` + `ditto` (no `cargo-bundle` needed). v0.2.4 universal `.zip` = **16.9 MB**. |
| [`s1dashu/quiet-md`](https://github.com/s1dashu/quiet-md) | Cross-platform Rust + GPUI app (4.5k★, MIT) shipping macOS/Win/Linux installers. | Uses **`gpui-base = "=1.0.0"`** (unstyled) rather than `gpui-component` so it controls window painting directly, vendors patched `gpui = "=0.3.0"` in `vendor/gpui`, and implements Linux tray directly on `zbus` (StatusNotifierItem). v0.2.16 macOS arm64 `.dmg` = **23.7 MB**. |
| [`ahonn/markraft`](https://github.com/ahonn/markraft) | Floating macOS Markdown notepad (103★, MIT). | Uses `gpui = "=0.3.0"` + `gpui-base = "=1.0.0"` and patches `gpui_platform_macos` locally. |
| [`cengizhankose/tellal`](https://github.com/cengizhankose/tellal) | Floating macOS panel with local voice synthesis (MIT). | GPUI floating utility with dedicated `packaging/` directory. |
| [`stevyhacker/LokalBot`](https://github.com/stevyhacker/LokalBot/tree/master/LinuxWindows) | On-device meeting transcription/dictation app (Win/Linux GPUI alpha). | Validates GPUI for local-inference dictation UX on non-Apple platforms. |
| [`pruven/saiki`](https://github.com/pruven/saiki) / [`mttzzz/poe2-oracle`](https://github.com/mttzzz/poe2-oracle) | Click-through keystroke overlay (Wayland/Win) and D3D11 game HUD overlay (Win). | Confirms GPUI handles transparent HUD/overlay surfaces on Linux and Windows (M2.5). |
| [`domenkozar/gpui-tray`](https://github.com/domenkozar/gpui-tray) | Dedicated native tray crate (`objc2` / `Shell_NotifyIconW` / `zbus`). | Currently pinned to `gpui-pre 0.3.4` / `gpui 0.2.2` — **not compatible with `gpui 0.3.0` / `gpui-kit 1.1.0` yet** without a fork/update. Watch it, don't depend on it today. |

---

## 5. Recommendation

**Choose Native Rust GPUI + `gpui-kit` (`1.1.0`, pinned exact) with `tray-icon` (or thin `objc2-app-kit` `NSStatusItem` on macOS) + `global-hotkey` + `objc2-app-kit` `NSPanel` HUD treatment.**

- **Confidence:** **High** (for Comilla specifically).
- **Why not `gpuix`:** `gpuix` wins on hot-reload ergonomics for pure UI work, and its README/architecture are genuinely thoughtful. For Comilla, however, it fails the hard gates right now:
  1. Standalone `bun build --compile` failed to resolve/embed `gpuix-native.darwin-arm64.node` on Bun `1.3.14` (`@gpuix/native@0.11.0`), blocking straightforward `.app` packaging.
  2. No merged tray API (PR #141 open), no global hotkey API, and no `NSPanel` floating/non-activating HUD options — Comilla would still have to write custom Rust + Objective-C bindings anyway.
  3. Shipping a 60+ MB JS runtime (and still needing `ort`, camera, and AX/UIA/AT-SPI native code) doubles the toolchain and build/signing surface with zero long-term payoff once M1.2/M2.3/M2.4 are in Rust.
  4. Single-maintainer bus factor (`remorses`) plus no Intel macOS build.
- **Note on `gpui-component` vs `gpui-base`:** Start M2.1 with `gpui-kit = "=1.1.0"` (styled `component` + `assets`) to move fast across Settings/Phrases/Dashboard. Follow `quiet-md`'s lesson if `gpui-component`'s default window styling fights the Comilla visual spec: `gpui-kit` lets you drop down to `default-features = false` (`gpui-base` only) without changing GPUI core.

---

## 6. Top 3 Risks for Native GPUI + `gpui-kit` (and Mitigations)

1. **Pre-1.0 GPUI API churn & macOS transparency/panel quirks.**
   - *Evidence:* `gpui` is `0.3.0`; `cx.open_window` changed return type to `Task<...>`; `Cap`, `quiet-md`, and `markraft` **all** carry local patches to `gpui` / `gpui_platform_macos` (notably Cap's Porter-Duff OVER patch for transparent rounded windows — directly relevant to Comilla's capsule HUD). `gpui-tray` is stuck on `gpui 0.2.2`.
   - *Mitigation:* Pin exact versions (`gpui-kit = "=1.1.0"`), isolate OS window/panel hacks (`NSPanel` level, `collectionBehavior`, `NSStatusItem`, `AXUIElement`) in a single thin `platform/macos.rs` module, and copy the `wingleeio/zed` Porter-Duff alpha check into the M2.2 HUD spike early before committing to vendoring GPUI.

2. **Slow cold/release compile cycle & large `target/` footprint.**
   - *Evidence:* 123.9 s cold debug build, 16.18 s 1-line incremental rebuild, 4.0 GB `target/` for a single-file scaffold (before adding `ort`, camera, and face-mesh crates).
   - *Mitigation:* Keep the UI shell in its own Cargo workspace member/crate (Cap's explicit advice in `desktop-gpui/Cargo.toml`), use `cargo check` (**1.57 s**) during edits, evaluate `gpui-kit`'s `hot-reload` (Subsecond / `dx serve`) if UI polish feels sluggish, and route full/release compiles through `coordinate` per AGENTS.md rule 8. Document `xcodebuild -downloadComponent MetalToolchain` for Xcode 26 CI runners.

3. **Event-loop & permission integration friction across macOS/Win/Linux (tray + hotkey + HUD + camera + AX).**
   - *Evidence:* Upstream GPUI provides none of tray, global hotkey, camera capture, or non-activating panel APIs. On macOS, `tray-icon` vs `objc2-app-kit` `NSStatusItem` interacts with `NSApplication` activation policy (`.accessory` / `LSUIElement=true`) and menu-bar lifecycle (`gpui` owns `NSApp.run()`).
   - *Mitigation:* Follow `vessel-audio/limen` (same `gpui-kit` + `global-hotkey` + `objc2-app-kit` stack) rather than inventing a custom loop. Spike the bare `.app` bundle (with `LSUIElement=true`, `Info.plist`, `NSStatusItem`, `global-hotkey`, and a transparent non-activating `NSPanel`) as the **first** M2.2 PR, and exercise the signed `.app` bundle (not just `cargo run`) per AGENTS.md rule 4.
