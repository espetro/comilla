import Foundation

/// One model process per dictation. The camera can continue to append frames
/// on the main actor while a read runs in the background.
final class Recognizer {
    nonisolated enum Failure: Error { case noMotion, noWords, noMatch, tooLong, engine }
    private static let appContents = Bundle.main.bundleURL.appending(path: "Contents")
    private let language: Language
    private let phrases: Phrases?
    /// Token bonuses from the local profile. Empty means the stock decoder.
    private let bonus: Data
    private let contents: URL
    private var recording: Recording
    private let updates = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))

    init(language: Language, phrases: Phrases? = nil, bonus: Data = Data(),
         contents: URL = Recognizer.appContents) {
        self.language = language
        self.phrases = phrases?.enabled == true ? phrases : nil
        self.bonus = bonus
        self.contents = contents
        recording = Recording(matchingPhrases: self.phrases != nil)
    }

    /// The first launch of a newly installed helper can take several seconds.
    /// Start it while the user sets up. Empty input makes it exit without a read.
    static func prepare(language: Language, contents: URL = appContents) async {
        let session = try? await Session.open(contents: contents, language: language, phrases: nil)
        try? session?.writer.close()
    }

    /// Returns true if there is a new window for the reader.
    @discardableResult
    func append(_ frame: MouthFrame) -> Bool {
        recording.append(frame)
        guard recording.hasUpdate else { return false }
        updates.continuation.yield()
        return true
    }

    func pause() {
        recording.endUtterance()
        if recording.hasUpdate { updates.continuation.yield() }
    }

    func finish() {
        pause()
        updates.continuation.finish()
    }

    /// Return false from onText to keep a partial result open to corrections.
    /// A final result ends the utterance, even when it stays in the app.
    /// onReading receives each reading of an utterance, for the opt-in history.
    func run(onDraft: (String) -> Void = { _ in },
             onReading: (_ text: String, _ final: Bool) -> Void = { _, _ in },
             onText: (_ text: String, _ final: Bool) async -> Bool) async throws {
        var session: Session?
        defer { session?.close() }
        var words = LiveWords()
        var receivedText = false
        var capitalize = true
        for await _ in updates.stream {
            while let window = recording.next() {
                try Task.checkCancellation()
                guard window.frames.count <= 250 else { throw Failure.tooLong }
                if session == nil {
                    session = try await Session.open(contents: contents, language: language,
                                                    phrases: phrases, bonus: bonus)
                }
                guard let session else { throw Failure.engine }
                let line = try await session.read(window)
                try Task.checkCancellation()
                if !window.final && recording.hasFinal { continue }
                var candidate = words
                let chunk: String
                if let phrases {
                    guard let i = Int(line), phrases.lines.indices.contains(i) else { continue }
                    chunk = phrases.lines[i]
                    onReading(chunk, window.final)
                } else {
                    let text = language.format(line, capitalize: capitalize)
                    onReading(text, window.final)
                    chunk = candidate.update(text, final: window.final)
                }
                if !chunk.isEmpty {
                    let accepted = await onText(chunk, window.final)
                    try Task.checkCancellation()
                    if !accepted && !window.final {
                        onDraft(candidate.draft.isEmpty ? chunk : chunk + " " + candidate.draft)
                        continue
                    }
                    receivedText = true
                }
                words = candidate
                onDraft(words.draft)
                if window.final && receivedText { capitalize = false }
            }
        }
        try Task.checkCancellation()
        guard session != nil else { throw Failure.noMotion }
        guard receivedText else { throw phrases == nil ? Failure.noWords : Failure.noMatch }
    }
}

/// Each read covers the utterance from its start. Write only words that
/// agree across reads. Wait for more context before writing the last word.
nonisolated struct LiveWords {
    private var previous: [String] = []
    private var written: [String] = []
    private var priorAgreement = 0

    var draft: String {
        previous.dropFirst(written.count).joined(separator: " ")
    }

    mutating func update(_ text: String, final: Bool) -> String {
        let words = text.split(separator: " ").map(String.init)
        let agreed = zip(previous, words).prefix { $0 == $1 }.count
        defer {
            if final {
                self = LiveWords()
            } else if previous != words {
                // A repeated guess adds no new evidence. If a word changed,
                // wait for another distinct reading to confirm it.
                priorAgreement = previous.isEmpty ? words.count : agreed
                previous = words
            }
        }
        if !final {
            guard words.count > previous.count, words.starts(with: written), agreed >= 2 else { return "" }
        }
        let end = final ? words.count : min(priorAgreement, agreed, previous.count - 1)
        let start = boundary(in: words)
        guard start < end else { return "" }
        written = Array(words.prefix(end))
        return words[start..<end].joined(separator: " ")
    }

    // A later read can add or remove words before the last word we typed.
    // Find the closest prefix by edit distance. Never edit the user's text.
    private func boundary(in words: [String]) -> Int {
        if words.starts(with: written) { return written.count }
        var costs = Array(0...words.count)
        for word in written {
            var next = [costs[0] + 1]
            for (i, candidate) in words.enumerated() {
                let replace = costs[i] + (word == candidate ? 0 : 1)
                next.append(min(replace, costs[i + 1] + 1, next[i] + 1))
            }
            costs = next
        }
        func rank(_ i: Int) -> (Int, Int, Int) {
            let anchored = i > 0 && words[i - 1] == written.last
            return (costs[i], anchored ? 0 : 1, abs(i - written.count))
        }
        return costs.indices.min { rank($0) < rank($1) } ?? written.count
    }
}

/// The helper accepts several windows on a private pipe. It returns one
/// line for each window and keeps the model in memory between reads.
private nonisolated struct Session: Sendable {
    let process: Process
    let writer: FileHandle
    let reader: FileHandle

    @concurrent
    static func open(contents: URL, language: Language, phrases: Phrases?,
                     bonus: Data = Data()) async throws -> Session {
        let model = ModelFiles(contents: contents).model(for: language)
        let process = Process()
        let input = Pipe(), output = Pipe()
        process.executableURL = contents.appending(path: "MacOS/lipread")
        var header = Data()
        var mode = ""
        if let phrases {
            guard phrases.language == language else { throw Recognizer.Failure.noMatch }
            header = try phrases.header(vocabulary: model.appendingPathExtension("txt"))
            mode = "--phrases"
        } else if !bonus.isEmpty {
            // Personalization weights travel through the pipe, never argv.
            header = bonus
            mode = "--bonus"
        }
        process.arguments = mode.isEmpty ? [model.path] : [model.path, mode]
        process.standardInput = input
        process.standardOutput = output
        let writer = input.fileHandleForWriting
        _ = fcntl(writer.fileDescriptor, F_SETNOSIGPIPE, 1)
        try Task.checkCancellation()
        try process.run()
        let session = Session(process: process, writer: writer, reader: output.fileHandleForReading)
        do {
            if !header.isEmpty { try writer.write(contentsOf: header) }
            return session
        } catch {
            session.close()
            throw error
        }
    }

    @concurrent
    func read(_ window: Recording.Window) async throws -> String {
        let timeout = DispatchWorkItem { if process.isRunning { process.terminate() } }
        DispatchQueue.global().asyncAfter(deadline: .now() + 20, execute: timeout)
        defer { timeout.cancel() }
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            // The helper uses the high bit for drafts. Pauses and stop always
            // get the complete decoder, even after a draft of the same length.
            let draftFlag: UInt32 = window.final ? 0 : 1 << 31
            var count = (UInt32(window.frames.count) | draftFlag).littleEndian
            try writer.write(contentsOf: withUnsafeBytes(of: &count) { Data($0) })
            try writer.write(contentsOf: window.pixels)
            var line = Data()
            while line.last != 10 {
                let bytes = reader.availableData
                guard !bytes.isEmpty, line.count < 65536 else { throw Recognizer.Failure.engine }
                line.append(bytes)
            }
            return String(decoding: line.dropLast(), as: UTF8.self)
        } onCancel: {
            if process.isRunning { process.terminate() }
        }
    }

    func close() {
        try? writer.close()
        if process.isRunning { process.terminate() }
    }
}
