# Release app-rs

`app-rs` is the GPUI shell. It is not the shipping app: the Swift app is, and has its [own release steps](releasing.md). Tags in the `vX.Y.Z-YYYYMMDD-N` scheme publish GitHub **pre-releases** (beta) automatically; anything else stays a person's decision (`docs/autonomy-policy.md`).

## What a release contains

| Platform | File | What it does |
| --- | --- | --- |
| macOS, Apple silicon | `Comilla-app-rs-X.Y.Z-macos-arm64.zip` | `Comilla GPUI.app`. Needs macOS 13.4 or later according to the ONNX Runtime build; no older or second Mac has been tried. |
| Windows x86_64 | `Comilla-app-rs-X.Y.Z-windows-x86_64-preview.zip` | Portable folder. Real camera, ONNX decode and UIA typing. The zip is still named preview because it has not been run on Windows hardware. `COMILLA_BACKEND=stub` still selects the stand-ins. |

Each comes with a `.sha256` file. Neither holds a recognition model. The English ONNX weights are research-only and must not be distributed, so a downloaded app stops at model setup unless the person already has the files. On Windows they go in `%APPDATA%\Comilla\Models\onnx-en-v1`. Linux is not packaged: `test.yml` builds and tests the app on Ubuntu, and a tarball job is a follow-up once it has run on a real desktop. ONNX Runtime is static there too, so the tarball needs the binary and a note about `libc++1` and `libc++abi1`.

## Version

`version` in `app-rs/Cargo.toml` is the only place to change it. The archive names, `Info.plist` and the tag follow it. It is separate from the Swift app's version.

## Cut a release

1. Set the version in `app-rs/Cargo.toml`, run `forge build` so `Cargo.lock` follows, and merge to `develop`.
2. Tag the commit `vX.Y.Z-YYYYMMDD-N` — the Cargo.toml version, the date, and an iteration number starting at 1 — and push the tag. Plain `vX.Y.Z` tags belong to the Swift app and do not trigger this workflow.
3. The `Release app-rs` run builds macOS and Windows and publishes a **prerelease** on that tag. It fails if the tag's version does not match `Cargo.toml`. Read its warnings: they say whether the macOS app was signed and notarized.
4. Check the prerelease's archives on real machines. Iteration N+1 on the same day gets the next number; the tag and version must still match.

A pull request that touches the packaging files builds the same archives as workflow artifacts, without secrets and without a release.

## Secrets

Set these under the repository's Actions secrets. `espetro/comilla` had none on 2026-12-22, and a fork does not inherit them from the repository it was forked from.

| Secret | Value |
| --- | --- |
| `COMILLA_SIGNING_IDENTITY` | Full `Developer ID Application: NAME (TEAMID)` name |
| `COMILLA_CERTIFICATE_P12_BASE64` | That certificate with its private key, exported as `.p12` and base64 encoded |
| `COMILLA_CERTIFICATE_PASSWORD` | Password of the `.p12` |
| `COMILLA_NOTARY_APPLE_ID` | Apple ID used for notarization |
| `COMILLA_NOTARY_TEAM_ID` | Developer team ID |
| `COMILLA_NOTARY_PASSWORD` | App-specific password for that Apple ID |
| `COMILLA_NOTARY_PROFILE` | Optional. Name of the temporary `notarytool` profile |

Without the certificate secrets the app is ad-hoc signed and Gatekeeper blocks a downloaded copy. Without the notary secrets it is signed and not notarized.

## Build locally

```sh
cd app-rs
./bundle.sh --release    # target/dist/*.zip and .sha256
```

This is ad-hoc signed unless `COMILLA_SIGNING_IDENTITY` is set. To notarize, also set `COMILLA_NOTARY_PROFILE` to a profile saved with `xcrun notarytool store-credentials`, as for the Swift app. The hardened runtime is on either way, with the camera entitlement from `Resources/Comilla.entitlements`.

On Windows, run `cargo build --release --locked` and then `./package-windows.sh` from Git Bash.

## ONNX Runtime

`ort` downloads a prebuilt ONNX Runtime at build time and links it statically, so there is no library to ship (see [ort-packaging.md](ort-packaging.md)). If that changes, `bundle.sh` copies the dylib into `Contents/Frameworks` and `package-windows.sh` copies any DLL found beside the exe. Neither path has run against a real dynamic build.

## Not done

- No app icon in the macOS bundle and no icon or version resource in the Windows exe.
- No disk image, installer or Windows code signing.
- License texts of the Rust crates are not collected.
- No Intel Mac build.
