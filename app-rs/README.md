# Comilla GPUI shell

The cross-platform shell for roadmap M2.1 and M2.2. It runs against stub capture, recognition and typing backends; the Swift app in `Sources/` is still what ships.

```sh
~/.forge/bin/forge build   # plain `cargo build` works where forge is not installed
~/.forge/bin/forge test
./bundle.sh                # target/Comilla GPUI.app, a menu-bar app (LSUIElement)
```

`COMILLA_DEMO=recording|review|settings|phrases` opens one surface at launch, and any value adds demo states to the options menu. Preferences live in `~/Library/Application Support/Comilla/gpui-shell-prefs.json`.

While it runs, the shell holds Control+P and Command+P system-wide. Turn a shortcut off in the window to give the combination back.
