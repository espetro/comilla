import Foundation
import Testing
@testable import Comilla

@MainActor
struct HistoryExportTests {
    private let support = URL.temporaryDirectory.appending(path: "export-\(UUID().uuidString)")
    private let suite = "export-\(UUID().uuidString)"

    private func store() throws -> History {
        History(support: support, defaults: try #require(UserDefaults(suiteName: suite)))
    }

    private func cleanUp() {
        try? FileManager.default.removeItem(at: support)
        UserDefaults.standard.removePersistentDomain(forName: suite)
    }

    private func record(_ history: History, text: String, corrections: [History.Correction] = [],
                        language: String = "en", latency: Int = 250) {
        var entry = History.Entry(
            language: language, modelVersion: "en-default@test",
            draftText: text, finalText: text, destinationApp: "com.example.editor",
            latencyMs: latency, insertOk: true)
        entry.corrections = corrections
        history.record(entry, drafts: 1, finals: 1, failure: nil)
    }

    private func object(_ data: Data) throws -> [String: Any] {
        try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    @Test func refusesWhenHistoryIsOff() throws {
        defer { cleanUp() }
        let history = try store()
        let dest = support.appending(path: "out")
        #expect(throws: DatasetExport.Failure.historyDisabled) {
            try history.export(to: dest)
        }
        #expect(!FileManager.default.fileExists(atPath: dest.path))
    }

    @Test func leftoverFileDoesNotExportAfterDisable() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        record(history, text: "hello world")
        history.enabled = false
        let dest = support.appending(path: "out")
        #expect(throws: DatasetExport.Failure.historyDisabled) {
            try history.export(to: dest)
        }
        #expect(!FileManager.default.fileExists(atPath: dest.path))
        #expect(!history.entries().isEmpty)
    }

    @Test func writesVersionedBundle() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        history.learns = true
        record(history, text: "hello word", corrections: [.init(from: "word", to: "world")])
        record(history, text: "goodbye", language: "es", latency: 40)

        let dest = support.appending(path: "out")
        let now = Date(timeIntervalSince1970: 1_766_404_800)
        let written = try history.export(to: dest, speakerID: "s1", now: now)

        #expect(written.schemaVersion == DatasetExport.schemaVersion)
        #expect(written.counts == .init(entries: 2, corrected: 1, noCrops: 2, withCrops: 0))
        #expect(written.consent == .init(historyEnabled: true, learnFromHistory: true,
                                         videoCapture: false, localOnly: true))
        #expect(written.provenance.checkpointLabel == "research-only")
        #expect(!written.provenance.trainable)
        #expect(written.crops.status == "no_crops")
        #expect(written.crops.labelsRows == 0)

        let manifestData = try Data(contentsOf: dest.appending(path: "manifest.json"))
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let manifest = try decoder.decode(DatasetExport.Manifest.self, from: manifestData)
        #expect(manifest == written)

        let lines = try String(contentsOf: dest.appending(path: "entries.jsonl"), encoding: .utf8)
            .split(separator: "\n", omittingEmptySubsequences: true)
        #expect(lines.count == 2)
        let first = try decoder.decode(DatasetExport.Row.self, from: Data(lines[0].utf8))
        let second = try decoder.decode(DatasetExport.Row.self, from: Data(lines[1].utf8))
        #expect(first.original == "hello word")
        #expect(first.corrected == "hello world")
        #expect(first.transcript == "hello world")
        #expect(first.labelSource == "user_corrected")
        #expect(first.cropStatus == "no_crops")
        #expect(first.durationMs == nil)
        #expect(first.latencyMs == 250)
        #expect(first.modelId == "en-default@test")
        #expect(first.speakerId == "s1")
        #expect(first.videoPath == nil)
        #expect(second.original == "goodbye")
        #expect(second.corrected == nil)
        #expect(second.labelSource == "model_output")
        #expect(second.language == "es")

        let labels = try Data(contentsOf: dest.appending(path: "labels/train.csv"))
        #expect(labels.isEmpty)

        for name in ["manifest.json", "entries.jsonl", "labels/train.csv"] {
            let path = dest.appending(path: name).path
            let mode = try FileManager.default.attributesOfItem(atPath: path)[.posixPermissions] as? Int
            #expect(mode == 0o600)
        }
        #expect(throws: DatasetExport.Failure.destinationExists) {
            try history.export(to: dest)
        }
    }

    @Test func schemaKeysStayStable() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        record(history, text: "hello")
        let dest = support.appending(path: "out")
        try history.export(to: dest)

        let manifest = try object(try Data(contentsOf: dest.appending(path: "manifest.json")))
        #expect(Set(manifest.keys) == [
            "schema_version", "exported_at", "counts", "date_range", "consent", "provenance", "crops"
        ])
        #expect((manifest["schema_version"] as? NSNumber)?.intValue == 1)
        let counts = try #require(manifest["counts"] as? [String: Any])
        #expect(Set(counts.keys) == ["entries", "corrected", "no_crops", "with_crops"])
        let consent = try #require(manifest["consent"] as? [String: Any])
        #expect(Set(consent.keys) == [
            "history_enabled", "learn_from_history", "video_capture", "local_only"
        ])
        let provenance = try #require(manifest["provenance"] as? [String: Any])
        #expect(Set(provenance.keys) == ["checkpoint_label", "trainable", "reason", "register_id"])
        #expect(provenance["checkpoint_label"] as? String == "research-only")
        let crops = try #require(manifest["crops"] as? [String: Any])
        #expect(Set(crops.keys) == ["status", "note", "labels_csv", "labels_format", "labels_rows"])
        #expect(crops["status"] as? String == "no_crops")

        let line = try #require(
            String(contentsOf: dest.appending(path: "entries.jsonl"), encoding: .utf8)
                .split(separator: "\n", omittingEmptySubsequences: true).first)
        let row = try object(Data(line.utf8))
        #expect(Set(row.keys) == [
            "id", "ts", "language", "original", "corrected", "latency_ms", "duration_ms",
            "model_id", "crop_status", "label_source", "transcript", "video_path",
            "speaker_id", "split", "license", "provenance_id", "missing_fields"
        ])
        #expect(row["crop_status"] as? String == "no_crops")
        #expect(row["duration_ms"] is NSNull)
        #expect(row["video_path"] is NSNull)
    }

    @Test func emptyHistoryStillWritesTheBundle() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        let dest = support.appending(path: "out")
        let manifest = try history.export(to: dest)
        #expect(manifest.counts.entries == 0)
        #expect(manifest.dateRange == nil)
        #expect(try String(contentsOf: dest.appending(path: "entries.jsonl"), encoding: .utf8).isEmpty)
        let json = try object(try Data(contentsOf: dest.appending(path: "manifest.json")))
        #expect(json["date_range"] is NSNull)
    }
}
