# SwiftUI design system — 1:1 spec

Ground truth for the GPUI port (M2.1+) and the doop canvas replica. Extracted from `Sources/Comilla/` on 2026-12-23. Every value below is copied from source, not approximated. When SwiftUI and this doc disagree, the Swift file wins — fix the doc in the same change.

## Color tokens (`ComillaMark.swift`)

| Token | SwiftUI | sRGB | Hex |
|---|---|---|---|
| coral | `Color(red: 1, green: 0.41, blue: 0.31)` | 255,105,79 | `#FF694F` |
| vermilion | `Color(red: 0.92, green: 0.14, blue: 0.04)` | 235,36,10 | `#EB240A` |
| lemon | `Color(red: 1, green: 0.91, blue: 0.52)` | 255,232,133 | `#FFE885` |
| graphite | `Color(red: 0.09, green: 0.086, blue: 0.085)` | 23,22,22 | `#171616` |
| paper (window bg, light) | `Color(red: 0.982, green: 0.978, blue: 0.97)` | 250,249,247 | `#FAF9F7` |
| window bg, dark | `Color(white: 0.145)` | 37,37,37 | `#252525` |

App tint is `.coral`. Semantic colors used: `.secondary` (secondary label), `.tertiary`, `.quaternary` (fill), `.separator`/`.quaternary` strokes, `.orange` for phrase problems, `.white.opacity()` overlays on dark surfaces.

## Typography

All text is `.system` (SF Pro). No custom fonts. Sizes below are in points; tracking values are explicit where SwiftUI sets them.

| Use | Spec |
|---|---|
| Window title "Comilla" | 14 semibold, h=38, centered |
| Viewfinder status | 21 semibold, tracking −0.45, lineLimit 1, minScale 0.85 |
| Viewfinder hint | 13 regular, primary @ 0.78, centered, max 2 lines |
| Live transcript | 17 medium, centered, max 3 lines, head truncation; draft at white @ 0.63 |
| Result transcript | 20 medium, lineSpacing 3, leading-aligned, scrollable |
| Result caption | `.callout` (~16), white @ 0.68 |
| Setup title | 24 semibold, tracking −0.55 |
| Setup detail | 14 regular, lineSpacing 2, primary @ 0.82, maxWidth 338, centered |
| Setup footer | 12 medium, secondary |
| HUD title | 13 semibold, lineLimit 1, minScale 0.9 |
| HUD detail | 11 medium, monospacedDigit, white @ 0.76 |
| HUD timer | 12 medium, monospacedDigit, white @ 0.80 |
| Controls rows | 13 medium labels; shortcut toggles 12 medium |
| Privacy footer | 11 medium, secondary, "On this Mac only · No microphone" with `lock.fill` |
| Sheet titles | `.title2.bold()` (~22 bold) |
| Sheet body | `.body`/`.callout` (~13/16), secondary for help text |

## Window metrics

- **Dashboard**: 402 × 493 pt. Padding h16, bottom 7. Header h38 + pb6. Viewfinder h208, corner radius 22 continuous. Controls padding h6 v11. Footer h34.
- **HUD panel** (`Indicator`): window 350 × 90; visible capsule 318 × 58 centered (16 pt inset each side), capsule radius = h/2. Graphite @ 0.97 fill, white @ 0.14 stroke, shadow black @ 0.27 radius 7 y 3.
- **Settings sheet**: 380 pt wide, padding 22, section spacing 14.
- **Phrases sheet**: 368 pt wide, padding 22.
- **Model setup**: same 402 × 493 window.

## Component specs

### Viewfinder (Dashboard center, 208 h)

- Base fill `Color.graphite`. Top overlay line h24, padding h16 top 9: status icon + text 12 medium @ 0.84, trailing timer (`m:ss` monospacedDigit) while active or "Clear"/"Preview" button.
- Idle (light scheme, no result): `ComillaBackdrop` — lemon @ 0.12 radial gradient centered (0.5, 0.4) r3→154 over lemon bg, plus dot-grid canvas (columns −24…24 step 8pt, rows −6…6 step 8pt, 1.5pt dots, alpha by radius; vermilion dots in light, lemon in dark). `ComillaMark` 84×84 in vermilion (light) / lemon (dark). Status 21 semibold + hint 13.
- Camera preview frame: 142 × 84, radius 20, mirrored, white @ 0.18 stroke.
- Recording with face: live text replaces status block.
- Result: transcript 20 medium + caption; pending/review shows an editable `TextEditor` (plain, white, coral caret) of the held words plus "These words have not been typed yet." Insert uses the edited text. Clear discards. Already-inserted result stays read-only.

### Controls block (below viewfinder)

Three rows separated by `Divider` inset 30 leading, row heights 44/43/43:

1. `globe` icon + "Language" | language picker (segmented if >1 language, else secondary text title)
2. `text.quote` + "Saved phrases" | "N active"/"Off" + chevron.right, opens phrases sheet
3. `keyboard` + "Shortcuts" | two small `.switch` toggles labeled "Ctrl P" and "⌘P" (12 medium); conflict state shows "Retry <label>" button

Setting row icon: 20 pt wide, 15 pt glyph, secondary.

### Actions row

HStack spacing 10: optional 44×44 quaternary circle `xmark` (cancel) + capsule button `maxWidth .infinity, minHeight 46`, font 14 semibold. Capsule fill: recording → coral with white text; idle light → graphite with white text; idle dark → `Color(white: 0.97)` with graphite text. Pressed: scale 0.98, opacity 0.85, 0.14 s ease-out.

Primary action titles (`Dictation.primaryAction`): "Start dictation" (no icon → coral 10pt dot), "Stop dictation" (`stop.fill`), "Stop preview", "Cancel" (`xmark`), "Finishing…" (spinner), "Insert in a field…" (`text.cursor`), "Set up camera" (`video`), "Enable direct typing" (`text.cursor`).

### HUD (`Indicator`, 350 × 90)

HStack spacing 11, padding leading 12 trailing 16, inner capsule 318 × 58:

- Leading 36×36: camera preview circle, spinner (starting/reading), or ComillaMark lemon padded 3.
- Title 13 semibold = `status` (or destination app while recording with field); detail 11 medium monospaced.
- Recording: `m:ss` timer 12 medium + coral circle 34×34 with `stop.fill` graphite glyph.
- Waiting: "Start" coral text button. Idle with pending: "Insert"/"Enable" coral. Idle cameraBlocked: "Settings" coral. Else "Open" coral.
- Active/waiting: trailing `xmark` cancel (22×30 hit area).

Detail strings: waiting "Click a field, then start"; inserted = destination or language title; recording no-field "Stop, then choose a field"/"Typing needs Accessibility"; recording with draft = draft text; recording no-preview "Keep one face in view"; review "Click a field, then insert"/"Enable direct typing"; fallback: "Saved phrases" / "N words" / language title.

Status strings (`Dictation.status`): idle "Type with your lips"; waiting "Choose a text field"; starting "Starting camera…"; recording "Face the camera"/"Preview"/"Typing in <app>"/"Recording"; reading "Finishing…"; inserted "Typed N words" (1 word → "Typed 1 word"); review "Ready to insert"; problem = message.

### Setup guide (replaces viewfinder+controls area)

Backdrop 154 h radius 22 (`ComillaBackdrop`), illustration per step, then: title 24 semibold tracking −0.55, detail 14 lineSpacing 2 maxWidth 338 centered, supplement, capsule CTA (same ActionStyle, 46 h, 14 semibold, optional `arrow.up.right`), footer h36.

Steps (`SetupStep`): `.camera` → `.typing` → `.practice` (`.repair` reachable from typing). Titles/details/action titles verbatim in `SetupGuide.swift`. Camera illustration: ComillaMark 76 + typewriter example words ("See you tomorrow." / "Hasta mañana.") with 2×20 capsule caret, 350 ms/word. Typing/repair illustration: 260-wide card r16 — "Accessibility" label, divider, ComillaMark 36 on lemon r9 tile + "Comilla" + "Allowed"/"No access" status. Practice: keycap(s) + "Direct typing is on" checkmark.

Keycap: 19 semibold rounded, h-padding 12, min 48×48, controlBackground r12 + separatorColor offset y4 (keycap bottom lip), shadow black @ 0.12 r6 y5.

### Settings sheet (380 w)

Title "Settings" title2 bold. Sections (headline ~13 semibold, spacing 14, dividers):

- "Dictation shortcuts": two small switches "Ctrl P"/"⌘P"; conflict → secondary callout "A shortcut is in use. Release it in the other app and try again."
- "Permissions": buttons "Camera…" and "Accessibility…" (open System Settings panes).
- "History": "Record history" switch, "Learn from history" switch (disabled unless recording on), callout "Keeps dictated text, app identifiers and counts on this Mac. Never video.", "Reset…" button with destructive confirm "Delete all history and counts?" / "You cannot undo this." (added by M4.1).
- "Advanced" disclosure (English only): "English model" radio group "Default · Auto-AVSR Base" / custom filename, explainer callout, "Choose custom model…"/"Replace custom model…" button, progress "Checking model…" with Cancel while importing.
- Footer: "Done" default-action button.

### Phrases sheet (368 w)

"Saved phrases" title2 bold + language title trailing. Explainer: "Enter one phrase per line. Keep each one under ten seconds. Pause between phrases when you dictate." TextEditor h148 r10 stroke quaternary, placeholder 2 lines (EN "I'll be right back.\\nCan I call you later." / ES "Vuelvo enseguida.\\n¿Te puedo llamar luego?"). Status line callout: problem (orange) or "Saved on this Mac only." (secondary) + "n / 50" monospacedDigit trailing. "Match only these phrases" label + switch (disabled when empty) + "Turn this off to dictate other words." Buttons: "Clear" (disabled when empty), "Cancel", "Save" (disabled on problem).

Phrase rules (`Phrases.swift`): ≤50 lines, ≤160 chars each, letters/punctuation only per language alphabet, no duplicates after normalization; English folds diacritics, Spanish allows áéíóúüñ.

### Menu bar menu (`ComillaOptions` inMenuBar)

Menu: primary action title (e.g. "Start dictation"/"Stop dictation"/"Insert in a field…", disabled while reading/sheet open) → "Open Comilla" → "Saved phrases…" (when ready) → divider → "Settings…" (⌘,) → "Setup…" → "Preview camera" → divider → "About Comilla" → "Quit Comilla" (⌘Q). Status item icon: ComillaMark template 19×19, or `stop.circle.fill` symbol while recording.

### Model setup (first run, 402 × 493)

Header "Comilla" 14 semibold h44. Backdrop 154 r22 with ComillaMark 82 (vermilion light / lemon dark). Title 24 semibold tracking −0.55: "Set up English" → stage rawValue while downloading. Detail 14 secondary lineSpacing 2 maxWidth 332. "Model terms for research and private study" link (13 pt) pre-download. Progress: linear bar + "N%" callout monospaced, maxWidth 288. Capsule CTA 46 h: "Download English · 1 GB" / "Try again" / "Cancel download". Footer "Camera off" 12 medium secondary h36.

## State → screen map

| State | Surface |
|---|---|
| First launch, no weights | Model setup |
| `setup != nil` | Setup guide (camera/typing/repair/practice) |
| idle, no result | Dashboard idle viewfinder |
| starting/recording/reading | Dashboard live viewfinder + HUD |
| inserted/review with transcript | Dashboard result viewfinder |
| pending non-empty | Dashboard result (pending caption) + HUD "Insert" |
| problem(msg) | Dashboard result viewfinder shows status |
| App inactive + phase ≠ idle | HUD panel bottom-center of screen |
| Sheet .settings/.phrases | Sheet over dashboard |

## Doop canvas

Replica frames live on canvas `c_14e742cb7af30b23` (design.localhost), page "SwiftUI — 1:1", beside the existing GPUI-spec frames on "Page 1". Frame HTML uses the same tokens; SF Pro renders via `-apple-system`.
