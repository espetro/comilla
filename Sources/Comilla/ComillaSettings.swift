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

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Settings").font(.title2.bold()).accessibilityAddTraits(.isHeader)
            VStack(alignment: .leading, spacing: 8) {
                Text("Dictation shortcuts").font(.headline)
                HStack(spacing: 22) {
                    ForEach(state.shortcuts, id: \.key) { shortcut in
                        Toggle(shortcut.key.label, isOn: state.binding(for: shortcut))
                            .toggleStyle(.switch).controlSize(.small)
                    }
                }
                if state.shortcuts.contains(where: \.conflict) {
                    Text("A shortcut is in use. Release it in the other app and try again.")
                        .foregroundStyle(.secondary).font(.callout)
                }
            }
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
        .onDisappear { importing?.cancel() }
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
