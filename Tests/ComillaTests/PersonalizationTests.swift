import Foundation
import Testing
@testable import Comilla

@MainActor
struct PersonalizationTests {
    private let support = URL.temporaryDirectory.appending(path: "profile-\(UUID().uuidString)")
    private let suite = "profile-\(UUID().uuidString)"

    private func store() throws -> (History, Personalization) {
        let defaults = try #require(UserDefaults(suiteName: suite))
        let history = History(support: support, defaults: defaults)
        return (history, Personalization(history: history, support: support))
    }

    private func cleanUp() {
        try? FileManager.default.removeItem(at: support)
        UserDefaults.standard.removePersistentDomain(forName: suite)
    }

    private func entry(_ text: String, corrections: [History.Correction] = []) -> History.Entry {
        var entry = History.Entry(language: "en", modelVersion: "en-default@test", draftText: text,
                                  finalText: text, destinationApp: nil, latencyMs: 10, insertOk: true)
        entry.corrections = corrections
        return entry
    }

    /// A small English vocabulary. Token 6 is "▁SAM".
    private func vocabulary() throws -> URL {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try "<blank>\n<unk>\n▁HI\n▁I\n'\nM\n▁SAM\n<eos>\n"
            .write(to: file, atomically: true, encoding: .utf8)
        return file
    }

    @Test func buildsWordsAndNamesFromTheHistory() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        history.record(entry("Hello Sam Smith", corrections: [
            .init(from: "hello sam", to: "Hello Sam Smith")
        ]), drafts: 1, finals: 1, failure: nil)

        let profile = try #require(personalization.profile())
        #expect(profile.profileVersion == PersonalizationProfile.version)
        #expect(profile.entries == 1)
        let english = try #require(profile.languages["en"])
        #expect(english.dictations == 1)
        #expect(english.corrections == 1)
        // The word the model did not know, weighted by how often it shows up.
        #expect(english.words["smith"] == 1.0)
        #expect(english.words["sam"] == 0.5)
        // The pair of names the user spelled out.
        #expect(english.ngrams["sam smith"] == 1.0)
    }

    @Test func anEmptyHistoryGivesNothingToTheDecoder() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        let profile = try #require(personalization.profile())
        #expect(profile.entries == 0)
        #expect(profile.languages.isEmpty)
        let vocabulary = try vocabulary()
        #expect(personalization.bonusHeader(language: .english, vocabulary: vocabulary).isEmpty)
    }

    @Test func storesAVersionedPrivateProfile() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        history.record(entry("Hello Sam Smith"), drafts: 1, finals: 1, failure: nil)
        _ = personalization.profile()

        let file = support.appending(path: "Comilla/profile.json")
        let json = try String(contentsOf: file, encoding: .utf8)
        #expect(json.contains("\"profile_version\":1"))
        let mode = try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
    }

    @Test func sendsTokenBonusesToTheHelper() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        history.record(entry("Hello Sam Smith", corrections: [
            .init(from: "hello sam", to: "Hello Sam Smith")
        ]), drafts: 1, finals: 1, failure: nil)

        let vocabulary = try vocabulary()
        let header = personalization.bonusHeader(language: .english, vocabulary: vocabulary)
        // The name pair lifts "sam" to the full weight. One line per token id,
        // then the blank line the pipe expects.
        #expect(header == Data("6 1000\n\n".utf8))
    }

    @Test func learningOffMeansStockDecode() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        history.record(entry("Hello Sam Smith"), drafts: 1, finals: 1, failure: nil)
        let vocabulary = try vocabulary()
        #expect(!personalization.bonusHeader(language: .english, vocabulary: vocabulary).isEmpty)

        history.learns = false
        #expect(personalization.profile() == nil)
        #expect(personalization.bonusHeader(language: .english, vocabulary: vocabulary).isEmpty)
        // The profile never outlives the permission to keep the history.
        #expect(!FileManager.default.fileExists(
            atPath: support.appending(path: "Comilla/profile.json").path))
    }

    @Test func theHistoryResetClearsTheProfile() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        history.record(entry("Hello Sam Smith"), drafts: 1, finals: 1, failure: nil)
        _ = personalization.profile()
        let file = support.appending(path: "Comilla/profile.json")
        #expect(FileManager.default.fileExists(atPath: file.path))

        try history.reset()
        #expect(!FileManager.default.fileExists(atPath: file.path))
        #expect(personalization.stored() == nil)
        #expect(history.entries().isEmpty)
    }

    @Test func aProfileFromAnotherBuildReadsAsAnEmptyOne() throws {
        defer { cleanUp() }
        let (history, personalization) = try store()
        history.enabled = true
        history.learns = true
        let file = support.appending(path: "Comilla/profile.json")
        try FileManager.default.createDirectory(at: support.appending(path: "Comilla"),
                                                withIntermediateDirectories: true)
        try Data("{\"profile_version\":99,\"languages\":{\"en\":{\"words\":{\"sam\":1.0}}}}"
            .utf8).write(to: file)
        // A shape we do not know is worth nothing.
        let stored = try #require(personalization.stored())
        #expect(stored.entries == 0)
        #expect(stored.languages.isEmpty)
    }
}
