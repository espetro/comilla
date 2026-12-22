import AVFoundation
import SwiftUI

struct SetupGuide: View {
    @Bindable var state: Dictation
    let step: SetupStep
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @AccessibilityFocusState private var readingTitle: Bool
    @State private var requesting = false
    @State private var checked = false
    @State private var wordCount = 1

    private var light: Bool { scheme == .light }
    private var example: String { state.language == .english ? "See you tomorrow." : "Hasta mañana." }

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                ComillaBackdrop(light: light)
                illustration
            }
            .frame(height: 154)
            .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
            .accessibilityHidden(true)
            Spacer(minLength: 12)
            Text(title)
                .font(.system(size: 24, weight: .semibold)).tracking(-0.55)
                .accessibilityAddTraits(.isHeader)
                .accessibilityFocused($readingTitle)
            Text(detail)
                .font(.system(size: 14)).lineSpacing(2)
                .foregroundStyle(.primary.opacity(0.82))
                .frame(maxWidth: 338).padding(.top, 8)
                .fixedSize(horizontal: false, vertical: true)
            supplement.padding(.top, 14)
            Spacer(minLength: 12)
            Button(action: advance) {
                HStack(spacing: 8) {
                    if requesting { ProgressView().controlSize(.small) }
                    Text(actionTitle)
                    if opensSettings { Image(systemName: "arrow.up.right") }
                }
                .font(.system(size: 14, weight: .semibold))
                .frame(maxWidth: .infinity, minHeight: 46).contentShape(Capsule())
            }
            .buttonStyle(ActionStyle(recording: false))
            .keyboardShortcut(.defaultAction)
            .disabled(requesting)
            footer.frame(height: 36)
        }
        .multilineTextAlignment(.center)
        .onChange(of: step, initial: true) {
            checked = false
            readingTitle = true
        }
        .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: step)
    }

    private var title: String {
        switch step {
        case .camera where state.cameraAccess == .restricted: "Camera access is restricted"
        case .camera where state.cameraBlocked: "Turn on camera access"
        case .camera: "Type with your lips"
        case .typing: state.hasAccess ? "Direct typing is on" : "Type in other apps"
        case .repair: "Reconnect Comilla"
        case .practice: "Try a short sentence"
        }
    }

    private var detail: String {
        switch step {
        case .camera where state.cameraAccess == .restricted:
            return "This Mac limits camera use. Check Screen Time or ask your administrator for access."
        case .camera where state.cameraBlocked:
            return "In System Settings, go to Privacy & Security → Camera. Turn on Comilla, then return here."
        case .camera:
            return "Comilla uses your camera to read your lips. Video stays on this Mac. The microphone stays off."
        case .typing where state.hasAccess:
            return "Comilla can read the field you select and type at your cursor. If you switch fields, typing stops."
        case .typing:
            return "Accessibility lets Comilla read the field you select and type at your cursor. In System Settings, turn on Comilla under Accessibility."
        case .repair:
            return "If Comilla or Silent Prompt is listed, select that entry and click −. Click + to add this copy of Comilla. Turn it on."
        case .practice:
            let phrase = state.phrases.enabled ? "one of your saved phrases." : "“\(example)”"
            if state.activeShortcuts.isEmpty {
                return "Click Start dictation. Click a field, then Start in the floating bar. Mouth \(phrase) Click Stop to finish."
            }
            return "Click a text field. Press \(state.shortcutHint). Wait for the lip preview, then mouth \(phrase) Press the same keys to stop."
        }
    }

    @ViewBuilder private var illustration: some View {
        switch step {
        case .camera:
            VStack(spacing: 10) {
                ComillaMark().frame(width: 76, height: 76)
                    .foregroundStyle(light ? Color.vermilion : .lemon)
                let words = example.split(separator: " ")
                Text(example).hidden()
                    .overlay(alignment: .leading) {
                        HStack(spacing: 3) {
                            Text(reduceMotion ? example : words.prefix(wordCount).joined(separator: " "))
                            Capsule().fill(light ? Color.vermilion : .lemon).frame(width: 2, height: 20)
                        }.fixedSize()
                    }
                    .font(.system(size: 17, weight: .medium))
                    .task(id: example) {
                        guard !reduceMotion else { return }
                        wordCount = 1
                        while wordCount < words.count {
                            do { try await Task.sleep(for: .milliseconds(350)) } catch { return }
                            wordCount += 1
                        }
                    }
            }
        case .typing, .repair:
            VStack(alignment: .leading, spacing: 10) {
                Label("Accessibility", systemImage: "accessibility")
                    .font(.system(size: 14, weight: .semibold))
                Divider()
                HStack(spacing: 9) {
                    ComillaMark().foregroundStyle(Color.vermilion).padding(6)
                        .frame(width: 36, height: 36)
                        .background(Color.lemon, in: RoundedRectangle(cornerRadius: 9))
                    Text("Comilla").fontWeight(.medium)
                    Spacer()
                    Label(state.hasAccess ? "Allowed" : "No access",
                          systemImage: state.hasAccess ? "checkmark.circle.fill" : "minus.circle")
                        .font(.system(size: 12, weight: .medium)).foregroundStyle(.secondary)
                }
            }
            .padding(15).frame(width: 260)
            .background(Color(nsColor: .windowBackgroundColor), in: RoundedRectangle(cornerRadius: 16))
            .shadow(color: .black.opacity(0.12), radius: 8, y: 4)
        case .practice:
            VStack(spacing: 18) {
                HStack(spacing: 12) {
                    if state.activeShortcuts.isEmpty {
                        keycap("Start dictation")
                    } else {
                        ForEach(state.activeShortcuts, id: \.slot) { shortcut in
                            if shortcut.slot != state.activeShortcuts.first?.slot { Text("or") }
                            HStack(spacing: 5) {
                                if !shortcut.stroke.modifierSymbols.isEmpty {
                                    keycap(shortcut.stroke.modifierSymbols)
                                }
                                keycap(shortcut.stroke.keyName)
                            }
                        }
                    }
                }
                Label("Direct typing is on", systemImage: "checkmark.circle.fill")
                    .font(.system(size: 13, weight: .medium))
            }
        }
    }

    private func keycap(_ key: String) -> some View {
        Text(key).font(.system(size: 19, weight: .semibold, design: .rounded))
            .padding(.horizontal, 12).frame(minWidth: 48, minHeight: 48)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
            .background(Color(nsColor: .separatorColor), in: RoundedRectangle(cornerRadius: 12).offset(y: 4))
            .shadow(color: .black.opacity(0.12), radius: 6, y: 5)
    }

    @ViewBuilder private var supplement: some View {
        switch step {
        case .camera:
            LanguagePicker(state: state)
        case .typing where !state.hasAccess:
            Button("Already on or can’t find Comilla?") { state.setup = .repair }
                .buttonStyle(.plain).underline()
        case .repair:
            Button("Show Comilla in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
            }
        case .practice:
            Label("Check the words before you send them.", systemImage: "text.magnifyingglass")
        default: EmptyView()
        }
    }

    @ViewBuilder private var footer: some View {
        if step == .typing && !state.hasAccess && state.cameraAccess == .authorized && state.transcript.isEmpty {
            Button("Try in Comilla without direct typing") {
                state.finishSetup()
                state.previewCamera()
            }.buttonStyle(.plain)
        } else if step == .repair {
            Button(checked ? "Still off. Check again" : "Check access again") {
                state.refreshAccess()
                checked = true
            }.buttonStyle(.plain)
        } else if step == .practice && state.transcript.isEmpty && !state.activeShortcuts.isEmpty {
            Text("Practice uses the camera and keeps the text here.")
                .font(.callout).foregroundStyle(.secondary)
        } else {
            Label("Camera off", systemImage: "video.slash")
                .font(.system(size: 12, weight: .medium)).foregroundStyle(.secondary)
        }
    }

    private var opensSettings: Bool {
        switch step {
        case .camera: state.cameraAccess == .denied
        case .typing, .repair: !state.hasAccess
        case .practice: false
        }
    }

    private var actionTitle: String {
        switch step {
        case .camera where state.cameraAccess == .restricted: "Close setup"
        case .camera where state.cameraBlocked: "Open Camera Settings"
        case .camera where state.cameraAccess == .notDetermined: "Continue to camera access"
        case .camera: "Continue"
        case .typing, .repair: state.hasAccess ? "Continue" : "Open Accessibility Settings"
        case .practice where !state.transcript.isEmpty: "Return to my text"
        case .practice: state.activeShortcuts.isEmpty ? "Start dictation" : "Practice in Comilla"
        }
    }

    private func advance() {
        switch step {
        case .camera where state.cameraAccess == .restricted: state.finishSetup()
        case .camera where state.cameraBlocked: state.openSettings(.camera)
        case .camera where state.cameraAccess == .authorized: state.setup = .typing
        case .camera:
            requesting = true
            Task {
                await state.requestCamera()
                requesting = false
            }
        case .typing, .repair:
            if state.hasAccess {
                state.setup = state.cameraAccess == .authorized ? .practice : .camera
            } else {
                state.openSettings(.accessibility)
            }
        case .practice:
            state.finishSetup()
            if state.transcript.isEmpty {
                if state.activeShortcuts.isEmpty { state.startFromWindow() }
                else { state.previewCamera() }
            }
        }
    }
}
