import Foundation
import Testing
@testable import Comilla

@MainActor
struct SettingsExportTests {
    private let support = URL.temporaryDirectory.appending(path: "settings-export-\(UUID().uuidString)")
    private let suite = "settings-export-\(UUID().uuidString)"

    private func store() throws -> History {
        History(support: support, defaults: try #require(UserDefaults(suiteName: suite)))
    }

    private func cleanUp() {
        try? FileManager.default.removeItem(at: support)
        UserDefaults.standard.removePersistentDomain(forName: suite)
    }

    private func parent() throws -> URL {
        let folder = support.appending(path: "picker-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    private func record(_ history: History, text: String) {
        let entry = History.Entry(
            language: "en", modelVersion: "en-default@test",
            draftText: text, finalText: text, destinationApp: "com.example.editor",
            latencyMs: 250, insertOk: true)
        history.record(entry, drafts: 1, finals: 1, failure: nil)
    }

    @Test func writesTheBundleInsideThePickedFolder() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        record(history, text: "hello world")
        let folder = try parent()
        let dest = DatasetExport.bundleURL(in: folder)
        let status = history.exportDataset(into: folder)
        #expect(status == DatasetExport.successMessage(entries: 1, path: dest.path))
        #expect(FileManager.default.fileExists(atPath: dest.appending(path: "manifest.json").path))
        #expect(FileManager.default.fileExists(atPath: dest.appending(path: "entries.jsonl").path))
        #expect(FileManager.default.fileExists(atPath: dest.appending(path: "labels/train.csv").path))
    }

    @Test func emptyHistoryStillExports() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        let folder = try parent()
        let dest = DatasetExport.bundleURL(in: folder)
        let status = history.exportDataset(into: folder)
        #expect(status == DatasetExport.successMessage(entries: 0, path: dest.path))
        #expect(status.contains("0 entries"))
        let data = try Data(contentsOf: dest.appending(path: "manifest.json"))
        let json = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let counts = try #require(json["counts"] as? [String: Any])
        #expect((counts["entries"] as? NSNumber)?.intValue == 0)
    }

    @Test func historyOffExplainsTheToggle() throws {
        defer { cleanUp() }
        let history = try store()
        let folder = try parent()
        let dest = DatasetExport.bundleURL(in: folder)
        let status = history.exportDataset(into: folder)
        #expect(status == DatasetExport.userMessage(for: .historyDisabled))
        #expect(status.contains("Record history"))
        #expect(!FileManager.default.fileExists(atPath: dest.path))
    }

    @Test func leftoverFileDoesNotExportAfterDisable() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        record(history, text: "hello world")
        history.enabled = false
        let folder = try parent()
        let dest = DatasetExport.bundleURL(in: folder)
        #expect(history.exportDataset(into: folder) == DatasetExport.userMessage(for: .historyDisabled))
        #expect(!FileManager.default.fileExists(atPath: dest.path))
        #expect(!history.entries().isEmpty)
    }

    @Test func existingDestinationIsAFriendlyError() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        record(history, text: "hello world")
        let folder = try parent()
        let dest = DatasetExport.bundleURL(in: folder)
        #expect(history.exportDataset(into: folder).contains("Exported 1 entry"))
        let status = history.exportDataset(into: folder)
        #expect(status == DatasetExport.userMessage(for: .destinationExists))
        #expect(status.contains("already"))
        let lines = try String(contentsOf: dest.appending(path: "entries.jsonl"), encoding: .utf8)
            .split(separator: "\n", omittingEmptySubsequences: true)
        #expect(lines.count == 1)
    }

    @Test func successCopyUsesEntryGrammar() {
        #expect(DatasetExport.successMessage(entries: 0, path: "/tmp/out")
            == "Exported 0 entries to /tmp/out.")
        #expect(DatasetExport.successMessage(entries: 1, path: "/tmp/out")
            == "Exported 1 entry to /tmp/out.")
        #expect(DatasetExport.successMessage(entries: 2, path: "/tmp/out")
            == "Exported 2 entries to /tmp/out.")
    }
}
