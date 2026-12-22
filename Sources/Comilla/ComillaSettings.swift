import SwiftUI
import UniformTypeIdentifiers

struct ComillaSettings: View {
    let state: Dictation
    @Environment(\.dismiss) private var dismiss
    @AppStorage(ModelFiles.customPreference) private var useCustom = false
    @State private var advanced = false
    @State private var choosing = false
    @State private var customName = ModelFiles().customName
    @State private var importing: Task<Void, Never>?
    @State private var error: String?
    @State private var confirmingReset = false
    @State private var resetError: String?
    @State private var confirmingExport = false
    @State private var exportStatus: String?
    @State private var recorder = ShortcutRecorder()
    @State private var recording: Shortcut.Slot?
    @State private var captureMessage: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Settings").font(.title2.bold()).accessibilityAddTraits(.isHeader)
            shortcutSettings
            Divider()
            VStack(alignment: .leading, spacing: 9) {
                Text("Permissions").font(.headline)
                HStack {
                    Button("Camera…") { state.openSettings(.camera) }
                    Button("Accessibility…") { state.openSettings(.accessibility) }
                }
            }
            Divider()
            historySettings
            if state.languages.contains(.english) {
                Divider()
                DisclosureGroup(isExpanded: $advanced) {
                    modelSettings.padding(.top, 10)
                } label: {
                    Text("Advanced").font(.headline)
                }
            }
            HStack {
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction).disabled(importing != nil)
            }
        }
        .padding(22).frame(width: 380).tint(.coral)
        .fileImporter(isPresented: $choosing,
                      allowedContentTypes: [UTType(filenameExtension: "safetensors") ?? .data]) { result in
            do { try importFile(result.get()) } catch { self.error = error.localizedDescription }
        }
        .interactiveDismissDisabled(importing != nil)
        .onDisappear {
            importing?.cancel()
            recorder.stop()
        }
    }

    private var shortcutSettings: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Shortcuts").font(.headline)
            ForEach(state.shortcuts, id: \.slot) { shortcut in
                HStack {
                    Text(shortcut.slot.title)
                    Spacer()
                    Text(shortcut.label).foregroundStyle(.secondary)
                    Button(recording == shortcut.slot ? "Press a key…" : "Record…") {
                        if recording == shortcut.slot {
                            recorder.stop()
                            recording = nil
                            captureMessage = nil
                        } else {
                            beginRecording(shortcut)
                        }
                    }
                    .controlSize(.small)
                }
            }
            if let captureMessage {
                Text(captureMessage).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            if state.shortcuts.contains(where: \.conflict) {
                Text("A shortcut is in use. Release it in the other app and try again.")
                    .foregroundStyle(.secondary).font(.callout)
            }
            Text("A letter, number or punctuation key needs Control, Option, Shift or Command. The two shortcuts cannot be the same.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Button("Restore defaults") {
                recorder.stop()
                recording = nil
                captureMessage = nil
                state.restoreDefaultShortcuts()
            }
        }
    }

    private func beginRecording(_ shortcut: Shortcut) {
        captureMessage = nil
        recording = shortcut.slot
        recorder.start { stroke in
            switch state.assign(stroke, to: shortcut) {
            case .ok:
                captureMessage = nil
                recording = nil
                return true
            case .missingModifier:
                captureMessage = "Add Control, Option, Shift or Command."
                return false
            case .conflict:
                captureMessage = "That combination is already used."
                return false
            }
        } cancel: {
            captureMessage = nil
            recording = nil
        }
    }

    private var historySettings: some View {
        @Bindable var history = state.history
        return VStack(alignment: .leading, spacing: 8) {
            Text("History").font(.headline)
            Toggle("Record history", isOn: $history.enabled)
                .toggleStyle(.switch).controlSize(.small)
            Toggle("Learn from history", isOn: $history.learns)
                .toggleStyle(.switch).controlSize(.small).disabled(!history.enabled)
            Text("Keeps dictated text, app identifiers and counts on this Mac. Never video.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let exportStatus {
                Text(exportStatus).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            Button("Export dataset…") { confirmingExport = true }
                .disabled(!history.enabled)
                .confirmationDialog("Export dictation history?", isPresented: $confirmingExport) {
                    Button("Choose folder…") { exportDataset(from: history) }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("The folder stays on this Mac. It contains dictated text pairs only: the recognized words and any corrections. No video, frames or audio.")
                }
            if let resetError {
                Text(resetError).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            Button("Reset…") { confirmingReset = true }
                .confirmationDialog("Delete all history and counts?", isPresented: $confirmingReset) {
                    Button("Delete", role: .destructive) {
                        do {
                            try history.reset()
                            resetError = nil
                        } catch {
                            resetError = error.localizedDescription
                        }
                    }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("You cannot undo this.")
                }
        }
    }

    private func exportDataset(from history: History) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = true
        panel.prompt = "Export"
        panel.message = "Choose a folder. Comilla writes a new Comilla Dataset bundle inside it."
        guard panel.runModal() == .OK, let parent = panel.url else { return }
        exportStatus = history.exportDataset(into: parent)
    }

    private var modelSettings: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("English model").font(.headline)
            if let customName {
                Picker("English model", selection: $useCustom) {
                    Text("Default · Auto-AVSR Base").tag(false)
                    Text(customName).lineLimit(1).truncationMode(.middle).tag(true)
                }
                .labelsHidden().pickerStyle(.radioGroup).disabled(importing != nil)
            }
            Text("Use a trusted Auto-AVSR Base .safetensors file with the default English vocabulary. Comilla keeps a local copy.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let error {
                Text(error).font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            if let importing {
                HStack {
                    ProgressView().controlSize(.small)
                    Text("Checking model…")
                    Spacer()
                    Button("Cancel") { importing.cancel() }
                }
            } else {
                Button(customName == nil ? "Choose custom model…" : "Replace custom model…") {
                    error = nil
                    choosing = true
                }
            }
        }
    }

    private func importFile(_ file: URL) {
        importing = Task {
            defer { importing = nil }
            do {
                try await ModelFiles().importEnglish(from: file)
                customName = file.lastPathComponent
                useCustom = true
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
    }
}
