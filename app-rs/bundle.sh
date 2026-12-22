#!/bin/sh
# Build and wrap the shell in a .app so macOS treats it as a menu-bar utility (LSUIElement).
#
#   ./bundle.sh                      debug build, ad-hoc signature, no archive
#   ./bundle.sh --release            optimized build, hardened runtime, zip and sha256 in target/dist
#   ./bundle.sh --release --no-build package the binary that is already in target/release
#
# A release is signed with COMILLA_SIGNING_IDENTITY when set, ad-hoc otherwise. It is notarized
# when COMILLA_NOTARY_PROFILE names a `notarytool` keychain profile. See docs/releasing-app-rs.md.
set -eu
cd "$(dirname "$0")"

usage="Usage: ./bundle.sh [--release [--no-build]]"
profile=debug
build=true
for arg in "$@"; do
    case "$arg" in
        --release) profile=release ;;
        --no-build) build=false ;;
        -h | --help) echo "$usage"; exit 0 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done

# The version in Cargo.toml is the only one. Info.plist, the archive name and the tag follow it.
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
identity=${COMILLA_SIGNING_IDENTITY:-}
if [ -n "${COMILLA_NOTARY_PROFILE:-}" ] && [ -z "$identity" ]; then
    echo "COMILLA_NOTARY_PROFILE needs COMILLA_SIGNING_IDENTITY." >&2
    exit 2
fi

if [ "$build" = true ]; then
    cargo="$HOME/.forge/bin/forge"
    [ -x "$cargo" ] || cargo=cargo
    if [ "$profile" = release ]; then
        "$cargo" build --release --locked
    else
        "$cargo" build
    fi
fi

target=${CARGO_TARGET_DIR:-target}
bin="$target/$profile/comilla-app"
app="$target/Comilla GPUI.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$bin" "$app/Contents/MacOS/"
minimum=$(otool -l "$bin" | awk '/LC_BUILD_VERSION/ { found = 1 } found && $1 == "minos" { print $2; exit }')
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>comilla-app</string>
<key>CFBundleIdentifier</key><string>app.comilla.gpui-shell</string>
<key>CFBundleName</key><string>Comilla</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundleVersion</key><string>$version</string>
<key>LSMinimumSystemVersion</key><string>$minimum</string>
<key>LSUIElement</key><true/>
<key>NSCameraUsageDescription</key><string>Comilla reads your lips from the camera while you dictate. Video never leaves this Mac.</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
plutil -lint -s "$app/Contents/Info.plist"

if [ "$profile" = debug ]; then
    codesign --force --sign - "$app"
    echo "$app"
    exit 0
fi

mkdir -p "$app/Contents/Resources/Licenses"
cp ../LICENSE "$app/Contents/Resources/Licenses/Comilla.txt"
cp ../crates/capture/models/LICENSE-APACHE-2.0 "$app/Contents/Resources/Licenses/Apache-2.0.txt"
cp THIRD-PARTY.md "$app/Contents/Resources/Licenses/"

# `ort` links ONNX Runtime statically today. If a later build links a dylib, it has to travel
# with the app, so look at what the binary really loads.
ort=$(otool -L "$bin" | awk '/libonnxruntime.*\.dylib/ { print $1; exit }')
if [ -n "$ort" ]; then
    name=$(basename "$ort")
    found=$(find "$target/$profile" -name "$name" | head -n 1)
    if [ -z "$found" ]; then
        echo "The binary loads $name, which is not under $target/$profile." >&2
        exit 1
    fi
    mkdir -p "$app/Contents/Frameworks"
    cp -L "$found" "$app/Contents/Frameworks/$name"
    install_name_tool -change "$ort" "@executable_path/../Frameworks/$name" "$app/Contents/MacOS/comilla-app"
fi
if otool -L "$app/Contents/MacOS/comilla-app" | tail -n +2 |
    grep -Ev '^[[:space:]]+(/System/|/usr/lib/|@executable_path/)'; then
    echo "The libraries above would be missing on another Mac." >&2
    exit 1
fi

if [ -n "$identity" ]; then
    set -- --timestamp --sign "$identity"
else
    echo "WARNING: no COMILLA_SIGNING_IDENTITY. Signing ad-hoc: Gatekeeper will block a downloaded copy." >&2
    set -- --sign -
fi
if [ -d "$app/Contents/Frameworks" ]; then
    codesign --force --options runtime "$@" "$app"/Contents/Frameworks/*.dylib
fi
# The same camera entitlement as the Swift app, which the hardened runtime requires.
codesign --force --options runtime --entitlements ../Resources/Comilla.entitlements "$@" "$app"
codesign --verify --deep --strict "$app"

dist="$target/dist"
mkdir -p "$dist"
zip="Comilla-app-rs-$version-macos-$(uname -m).zip"
rm -f "$dist/$zip" "$dist/$zip.sha256"
if [ -n "${COMILLA_NOTARY_PROFILE:-}" ]; then
    upload="$dist/notary-upload.zip"
    ditto -c -k --keepParent "$app" "$upload"
    xcrun notarytool submit "$upload" --keychain-profile "$COMILLA_NOTARY_PROFILE" --wait
    xcrun stapler staple "$app"
    xcrun stapler validate "$app"
    rm "$upload"
else
    echo "WARNING: not notarized." >&2
fi
ditto -c -k --keepParent "$app" "$dist/$zip"
(cd "$dist" && shasum -a 256 "$zip" > "$zip.sha256")
echo "$dist/$zip"
