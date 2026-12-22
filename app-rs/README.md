# Comilla GPUI shell

The cross-platform shell for roadmap M2.1 and M2.2. It runs against stub capture, recognition and typing backends; the Swift app in `Sources/` is still what ships.

```sh
~/.forge/bin/forge build   # plain `cargo build` works where forge is not installed
~/.forge/bin/forge test
./bundle.sh                # target/Comilla GPUI.app, a menu-bar app (LSUIElement)
```

`COMILLA_DEMO=recording|review|settings|phrases|model` opens one surface at launch, and any value adds demo states to the options menu. `model` opens first-run model setup against an empty temporary folder. `COMILLA_APPEARANCE=light|dark` overrides the system appearance. `COMILLA_STUB_DOWNLOAD=checksum|unavailable|conversion` makes the stub model download fail that way. Preferences live in `~/Library/Application Support/Comilla/gpui-shell-prefs.json`.

On the first launch, when that file does not exist yet, the shell imports the Swift app's settings from `~/Library/Preferences/app.silentprompt.mac.plist`: language, setup state, history toggles, saved phrases, the custom English model and both dictation shortcuts. The import only reads; later changes in either app are not synced.

The shell reads models the Swift app installed under `~/Library/Application Support/Comilla/Models/` and never writes there. Its download is a stub that writes placeholder files to `~/Library/Application Support/Comilla/gpui-shell-stub-models`.

View tests in `src/views/tests.rs` run on gpui's headless test platform, so they check layout, paint and keyboard handling without opening a window. They do not check how anything looks.

While it runs, the shell holds Control+P and Command+P system-wide. Turn a shortcut off in the window to give the combination back.
