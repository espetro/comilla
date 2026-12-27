import Foundation
import Testing
@testable import Comilla

@MainActor
struct HistoryTests {
    private let support = URL.temporaryDirectory.appending(path: "history-\(UUID().uuidString)")
    private let suite = "history-\(UUID().uuidString)"

    private func store() throws -> History {
        History(support: support, defaults: try #require(UserDefaults(suiteName: suite)))
    }

    private func cleanUp() {
        try? FileManager.default.removeItem(at: support)
        UserDefaults.standard.removePersistentDomain(forName: suite)
    }

    private func dictation(app: String? = "com.example.editor") -> DictationLog {
        var log = DictationLog(language: .english, modelVersion: "en-default@test")
        log.destinationApp = app
        log.reading("hello word", final: false)
        log.reading("hello world", final: true)
        return log
    }

    @Test func offByDefaultAndWritesNothing() throws {
        defer { cleanUp() }
        let history = try store()
        #expect(!history.enabled && !history.learns && !history.mayLearn)
        let entry = dictation().save(to: history, text: "hello world", held: false)
        history.inserted(entry, held: "a", reviewed: "b", app: "com.example.editor")
        history.insertFailed(.rejected)
        #expect(!FileManager.default.fileExists(atPath: support.path))
    }

    @Test func writesAndReadsBack() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        var log = dictation()
        let now = ContinuousClock.now
        log.stop(at: now)
        log.save(to: history, text: "hello world", held: false, now: now + .milliseconds(250))

        let reopened = try store()
        #expect(reopened.enabled)
        let entry = try #require(reopened.entries().first)
        #expect(entry.draftText == "hello word")
        #expect(entry.finalText == "hello world")
        #expect(entry.latencyMs == 250)
        #expect(entry.insertOk && entry.corrections.isEmpty)
        #expect(reopened.metrics() == History.Metrics(
            dictations: 1, drafts: 1, finals: 1, appSuccesses: ["com.example.editor": 1]))

        let file = support.appending(path: "Comilla/history.jsonl")
        let line = try String(contentsOf: file, encoding: .utf8)
        for key in ["id", "ts", "language", "model_version", "draft_text", "final_text",
                    "corrections", "destination_app", "latency_ms", "insert_ok"] {
            #expect(line.contains("\"\(key)\":"))
        }
        let mode = try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
    }

    @Test func laterInsertionAppendsAndKeepsTheEdit() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        var log = dictation(app: nil)
        log.failed(.noField)
        log.failed(.rejected)
        let entry = log.save(to: history, text: "hello world", held: true)
        history.insertFailed(.rejected)
        history.inserted(entry, held: "hello world", reviewed: "hello, world", app: "com.example.chat")

        #expect(history.entries().count == 1)
        let saved = try #require(history.entries().first)
        #expect(saved.insertOk && saved.destinationApp == "com.example.chat")
        #expect(saved.corrections == [.init(from: "hello world", to: "hello, world")])
        #expect(history.metrics().insertFailures == ["no_field": 1, "rejected": 1])
        #expect(history.metrics().appSuccesses == ["com.example.chat": 1])
        let text = try String(contentsOf: support.appending(path: "Comilla/history.jsonl"), encoding: .utf8)
        #expect(text.split(separator: "\n").count == 2)
    }

    @Test func resetDeletesEverythingEvenWhenOff() throws {
        defer { cleanUp() }
        let history = try store()
        history.enabled = true
        let entry = dictation().save(to: history, text: "hello world", held: true)
        history.enabled = false
        try history.reset()
        try history.reset()
        #expect(history.entries().isEmpty)
        #expect(history.metrics() == History.Metrics())

        // A held dictation must not return after it was deleted.
        history.enabled = true
        history.inserted(entry, held: "hello world", reviewed: "hello world", app: nil)
        #expect(history.entries().isEmpty)
    }
}
