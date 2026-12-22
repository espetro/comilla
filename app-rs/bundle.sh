#!/bin/sh
# Build and wrap the shell in a .app so macOS treats it as a menu-bar utility (LSUIElement).
set -eu
cd "$(dirname "$0")"
~/.forge/bin/forge build
app="target/Comilla GPUI.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp target/debug/comilla-app "$app/Contents/MacOS/"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>comilla-app</string>
<key>CFBundleIdentifier</key><string>app.comilla.gpui-shell</string>
<key>CFBundleName</key><string>Comilla</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>LSUIElement</key><true/>
<key>NSCameraUsageDescription</key><string>Comilla reads your lips from the camera while you dictate. Video never leaves this Mac.</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force --sign - "$app"
echo "$PWD/$app"
