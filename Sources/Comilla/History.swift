import Foundation
import Observation

/// Opt-in record of dictations and local counters. Text metadata only: never
/// video, frames, pixels or window titles. Nothing here leaves the Mac.
///
/// `history.jsonl` is append-only. A later change to a dictation appends a new
/// line with the same `id`, and the last line for an `id` wins.
@Observable
final class History {
    static let recordPreference = "recordHistory"
    static let learnPreference = "learnFromHistory"

    nonisolated struct Correction: Codable, Equatable {
        let from: String
        let to: String
    }

    nonisolated struct Entry: Codable, Equatable {
        var id = UUID()
        var ts = Date()
        let language: String
        let modelVersion: String
        /// The last draft reading of each utterance, before the complete decode.
        let draftText: String
        /// The words Comilla typed or held for insertion.
        let finalText: String
        /// Edits the user made during review. Accessibility cannot report edits
        /// made in the destination field after insertion, so those are never
        /// here. An empty list does not mean the text was right.
        var corrections: [Correction] = []
        /// Bundle identifier only.
        var destinationApp: String?
        /// From stop to the last recognized word.
        let latencyMs: Int
        var insertOk: Bool

        enum CodingKeys: String, CodingKey {
            case id, ts, language, corrections
            case modelVersion = "model_version"
            case draftText = "draft_text"
            case finalText = "final_text"
            case destinationApp = "destination_app"
            case latencyMs = "latency_ms"
            case insertOk = "insert_ok"
        }
    }

    nonisolated enum InsertFailure: String {
        case noAccess = "no_access"
        case noField = "no_field"
        case rejected
    }

    nonisolated struct Metrics: Codable, Equatable {
        var dictations = 0
        var drafts = 0
        var finals = 0
        var insertFailures: [String: Int] = [:]
        var appSuccesses: [String: Int] = [:]

        enum CodingKeys: String, CodingKey {
            case dictations, drafts, finals
            case insertFailures = "insert_failures"
            case appSuccesses = "app_successes"
        }
    }

    /// Off until the user turns it on. While off, nothing is written.
    var enabled: Bool {
        didSet {
            defaults.set(enabled, forKey: Self.recordPreference)
            if !mayLearn { forgetProfile() }
        }
    }
    /// Permission for the personalization profile to read the history.
    var learns: Bool {
        didSet {
            defaults.set(learns, forKey: Self.learnPreference)
            if !mayLearn { forgetProfile() }
        }
    }
    var mayLearn: Bool { enabled && learns }

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let folder: URL
    private var log: URL { folder.appending(path: "history.jsonl") }
    private var counters: URL { folder.appending(path: "metrics.json") }

    init(support: URL = .applicationSupportDirectory, defaults: UserDefaults = .standard) {
        folder = support.appending(path: "Comilla")
        self.defaults = defaults
        enabled = defaults.bool(forKey: Self.recordPreference)
        learns = defaults.bool(forKey: Self.learnPreference)
    }

    func entries() -> [Entry] {
        guard let data = try? Data(contentsOf: log) else { return [] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var entries: [Entry] = []
        var index: [UUID: Int] = [:]
        for line in data.split(separator: UInt8(ascii: "\n")) {
            // Skip a line cut short by a crash or a full disk.
            guard let entry = try? decoder.decode(Entry.self, from: line) else { continue }
            if let i = index[entry.id] {
                entries[i] = entry
            } else {
                index[entry.id] = entries.count
                entries.append(entry)
            }
        }
        return entries
    }

    func metrics() -> Metrics {
        guard let data = try? Data(contentsOf: counters) else { return Metrics() }
        return (try? JSONDecoder().decode(Metrics.self, from: data)) ?? Metrics()
    }

    // Recording is best effort. A full disk must never interrupt dictation.
    func record(_ entry: Entry, drafts: Int, finals: Int, failure: InsertFailure?) {
        guard enabled, (try? append(entry)) != nil else { return }
        count {
            $0.dictations += 1
            $0.drafts += drafts
            $0.finals += finals
            if let failure { $0.insertFailures[failure.rawValue, default: 0] += 1 }
            if entry.insertOk, let app = entry.destinationApp { $0.appSuccesses[app, default: 0] += 1 }
        }
    }

    /// The user inserted held words after review. `reviewed` differs from `held`
    /// only if the user edited the words first.
    func inserted(_ entry: Entry, held: String, reviewed: String, app: String?) {
        // Never bring back a dictation that the user has deleted.
        guard enabled, entries().contains(where: { $0.id == entry.id }) else { return }
        var entry = entry
        if reviewed != held { entry.corrections.append(Correction(from: held, to: reviewed)) }
        entry.destinationApp = app
        entry.insertOk = true
        guard (try? append(entry)) != nil else { return }
        if let app { count { $0.appSuccesses[app, default: 0] += 1 } }
    }

    func insertFailed(_ failure: InsertFailure) {
        guard enabled else { return }
        count { $0.insertFailures[failure.rawValue, default: 0] += 1 }
    }

    /// Deletes every dictation and counter. It works while recording is off.
    func reset() throws {
        for file in [log, counters] {
            do {
                try FileManager.default.removeItem(at: file)
            } catch CocoaError.fileNoSuchFile {}
        }
        // The profile is derived from the history, so it goes with it.
        forgetProfile()
    }

    /// The personalization profile never outlives the permission to keep the
    /// history it was built from.
    private func forgetProfile() {
        try? FileManager.default.removeItem(at: folder.appending(path: "profile.json"))
    }

    private func append(_ entry: Entry) throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = .sortedKeys
        var line = try encoder.encode(entry)
        line.append(UInt8(ascii: "\n"))
        let files = FileManager.default
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        if !files.fileExists(atPath: log.path) {
            guard files.createFile(atPath: log.path, contents: nil, attributes: [.posixPermissions: 0o600])
            else { throw CocoaError(.fileWriteUnknown) }
        }
        let file = try FileHandle(forWritingTo: log)
        defer { try? file.close() }
        try file.seekToEnd()
        try file.write(contentsOf: line)
    }

    private func count(_ change: (inout Metrics) -> Void) {
        var metrics = metrics()
        change(&metrics)
        guard let data = try? JSONEncoder().encode(metrics),
              (try? data.write(to: counters, options: .atomic)) != nil else { return }
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: counters.path)
    }
}

/// Gathers one dictation in memory. It becomes history only if it completes.
nonisolated struct DictationLog {
    let language: Language
    let modelVersion: String
    var destinationApp: String?
    private(set) var failure: History.InsertFailure?
    private var draft: String?
    private var utterances: [String] = []
    private var drafts = 0
    private var finals = 0
    private var stopped: ContinuousClock.Instant?

    init(language: Language, modelVersion: String) {
        self.language = language
        self.modelVersion = modelVersion
    }

    mutating func reading(_ text: String, final: Bool) {
        if final {
            finals += 1
            // A short utterance can end before any draft.
            utterances.append(draft ?? text)
            draft = nil
        } else {
            drafts += 1
            draft = text
        }
    }

    /// Only the first failure counts. Later words are held for the same reason.
    mutating func failed(_ reason: History.InsertFailure) {
        if failure == nil { failure = reason }
    }

    mutating func stop(at now: ContinuousClock.Instant = .now) { stopped = now }

    @MainActor
    @discardableResult
    func save(to history: History, text: String, held: Bool,
              now: ContinuousClock.Instant = .now) -> History.Entry {
        let latency = stopped.map { $0.duration(to: now) / .milliseconds(1) } ?? 0
        let entry = History.Entry(
            language: language.rawValue, modelVersion: modelVersion,
            draftText: utterances.filter { !$0.isEmpty }.joined(separator: " "), finalText: text,
            destinationApp: destinationApp, latencyMs: Int(latency), insertOk: !held
        )
        history.record(entry, drafts: drafts, finals: finals, failure: failure)
        return entry
    }
}
