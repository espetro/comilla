import Foundation
import Testing
@testable import Comilla

@MainActor
struct ReviewTests {
    private let support = URL.temporaryDirectory.appending(path: "review-\(UUID().uuidString)")
    private let suite = "review-\(UUID().uuidString)"

    private func session(historyOn: Bool = true) throws -> Dictation {
        let defaults = try #require(UserDefaults(suiteName: suite))
        let history = History(support: support, defaults: defaults)
        history.enabled = historyOn
        return Dictation(languages: [.english], history: history, defaults: defaults)
    }

    private func cleanUp() {
        try? FileManager.default.removeItem(at: support)
        UserDefaults.standard.removePersistentDomain(forName: suite)
    }

    @Test func editThenInsertStoresACorrectionAndInsertsTheEditedText() throws {
        defer { cleanUp() }
        let state = try session()
        state.enterReview(holding: "hello word")
        #expect(state.phase == .review && state.holdingForInsert)
        state.revisePending("hello world")
        #expect(state.pending == "hello world")
        state.finishHeldInsert(app: "com.example.chat", name: "Chat")

        #expect(state.phase == .inserted)
        #expect(state.pending.isEmpty && !state.holdingForInsert)
        #expect(state.transcript == "hello world")
        #expect(state.destination == "Chat")
        let saved = try #require(state.history.entries().first)
        #expect(saved.insertOk)
        #expect(saved.finalText == "hello word")
        #expect(saved.corrections == [.init(from: "hello word", to: "hello world")])
        let row = DatasetExport.row(from: saved, speakerID: nil)
        #expect(row.labelSource == "user_corrected")
        #expect(row.corrected == "hello world")
    }

    @Test func insertWithoutAnEditRecordsNoCorrection() throws {
        defer { cleanUp() }
        let state = try session()
        state.enterReview(holding: "hello world")
        state.finishHeldInsert(app: "com.example.editor")
        let saved = try #require(state.history.entries().first)
        #expect(saved.insertOk && saved.corrections.isEmpty)
        let row = DatasetExport.row(from: saved, speakerID: nil)
        #expect(row.labelSource == "model_output")
        #expect(row.corrected == nil)
    }

    @Test func lastOccurrenceOfHeldWordsIsWhatGetsReplaced() throws {
        defer { cleanUp() }
        let state = try session()
        state.enterReview(holding: "hello world", transcript: "please send hello world")
        state.revisePending("hello, world")
        state.finishHeldInsert(app: "com.example.chat")
        #expect(state.transcript == "please send hello, world")
        let saved = try #require(state.history.entries().first)
        #expect(saved.finalText == "please send hello world")
        #expect(saved.corrections == [.init(from: "hello world", to: "hello, world")])
        let row = DatasetExport.row(from: saved, speakerID: nil)
        #expect(row.transcript == "please send hello, world")
    }

    @Test func discardDoesNotRecordACorrection() throws {
        defer { cleanUp() }
        let state = try session()
        state.enterReview(holding: "hello word")
        state.revisePending("hello world")
        state.clear()
        #expect(state.phase == .idle && state.pending.isEmpty && !state.holdingForInsert)
        let saved = try #require(state.history.entries().first)
        #expect(!saved.insertOk && saved.corrections.isEmpty)
    }

    @Test func historyOffStillInsertsTheEditedTextAndWritesNothing() throws {
        defer { cleanUp() }
        let state = try session(historyOn: false)
        state.enterReview(holding: "hello word")
        state.revisePending("hello world")
        state.finishHeldInsert(app: "com.example.chat")
        #expect(state.transcript == "hello world")
        #expect(state.history.entries().isEmpty)
        #expect(!FileManager.default.fileExists(atPath: support.path))
    }

    @Test func emptyReviewDisablesInsertAndIgnoresEditsWhenIdle() throws {
        defer { cleanUp() }
        let state = try session()
        state.updateAccess(camera: .authorized, typing: true)
        state.revisePending("should ignore")
        #expect(state.pending.isEmpty && !state.holdingForInsert)

        state.enterReview(holding: "hello world")
        #expect(state.primaryAction().title == "Insert in a field…")
        #expect(state.pendingInsertable)
        state.revisePending("   \n")
        #expect(!state.pendingInsertable)
        state.insertPending()
        #expect(state.phase == .review && state.holdingForInsert)
        state.revisePending("hello world")
        #expect(state.pendingInsertable)
    }
}
