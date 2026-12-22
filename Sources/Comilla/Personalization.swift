import Foundation

/// A versioned summary of what this user says often. It is built only from
/// the opt-in history and it stays on the Mac: no audio, no video, no window
/// titles. It is a hint for the decoder, nothing else.
///
/// The profile is a small JSON document in Application Support. The version
/// field lets a later build change the shape without reading an old file.
nonisolated struct PersonalizationProfile: Codable, Equatable {
    static let version = 1

    var profileVersion: Int
    /// History entries the profile was built from.
    var entries: Int
    /// Keyed by language raw value.
    var languages: [String: LanguageProfile]

    enum CodingKeys: String, CodingKey {
        case profileVersion = "profile_version"
        case entries, languages
    }

    nonisolated struct LanguageProfile: Codable, Equatable {
        /// Words and jargon, weighted by how often they appear.
        var words: [String: Double] = [:]
        /// Word pairs that follow each other, weighted the same way.
        var ngrams: [String: Double] = [:]
        /// Saved phrases the user actually used, with their counts.
        var phrases: [String: Int] = [:]
        var dictations: Int = 0
        var corrections: Int = 0
    }

    init(profileVersion: Int = PersonalizationProfile.version,
         entries: Int = 0,
         languages: [String: LanguageProfile] = [:]) {
        self.profileVersion = profileVersion
        self.entries = entries
        self.languages = languages
    }

    /// Read a profile written by an older or newer build. A shape we do not
    /// know is worth nothing, so it decodes as an empty profile.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decodeIfPresent(Int.self, forKey: .profileVersion)
        guard version == PersonalizationProfile.version else {
            profileVersion = PersonalizationProfile.version
            entries = 0
            languages = [:]
            return
        }
        profileVersion = PersonalizationProfile.version
        entries = try container.decodeIfPresent(Int.self, forKey: .entries) ?? 0
        languages = try container.decodeIfPresent([String: LanguageProfile].self, forKey: .languages) ?? [:]
    }
}

/// Turns history entries into a profile. The rules are small on purpose:
/// what the user spelled out after a wrong reading, and what the user says
/// often enough to look like a name.
nonisolated enum PersonalizationBuilder {
    /// Build a profile from the history and the saved phrases.
    ///
    /// - Parameters:
    ///   - entries: the history entries to read.
    ///   - savedPhrases: saved phrases per language raw value.
    static func build(entries: [History.Entry],
                      savedPhrases: [String: [String]]) -> PersonalizationProfile {
        var words: [String: [String: Int]] = [:]
        var ngrams: [String: [String: Int]] = [:]
        var phrases: [String: [String: Int]] = [:]
        var dictations: [String: Int] = [:]
        var corrections: [String: Int] = [:]

        for entry in entries {
            let key = entry.language
            let language = Language(rawValue: key) ?? .english
            dictations[key, default: 0] += 1
            corrections[key, default: 0] += entry.corrections.count

            // What the user typed after a wrong reading is the strongest
            // signal there is: the model does not know these words yet.
            for correction in entry.corrections {
                let to = tokens(in: correction.to, language: language).map(\.text)
                let from = tokens(in: correction.from, language: language).map(\.text)
                let known = Set(from)
                let pairs = Set(zip(from, from.dropFirst()).map { $0 + " " + $1 })
                for pair in zip(to, to.dropFirst()).map({ $0 + " " + $1 })
                where !pairs.contains(pair) {
                    ngrams[key, default: [:]][pair, default: 0] += 1
                }
                for token in to where !known.contains(token) {
                    words[key, default: [:]][token, default: 0] += 1
                }
            }

            // A capitalized word that does not open the text is a name.
            let final = tokens(in: entry.finalText, language: language)
            for (index, token) in final.enumerated() where index > 0 && token.capitalized {
                words[key, default: [:]][token.text, default: 0] += 1
            }
            for index in 1..<max(1, final.count) where final[index].capitalized
                && final[index - 1].capitalized {
                ngrams[key, default: [:]][final[index - 1].text + " " + final[index].text,
                                         default: 0] += 1
            }

            // Saved phrases the user kept using.
            let text = final.map(\.text)
            for phrase in savedPhrases[key] ?? [] {
                let wanted = tokens(in: phrase, language: language).map(\.text)
                guard !wanted.isEmpty, contains(text, wanted) else { continue }
                phrases[key, default: [:]][phrase, default: 0] += 1
            }
        }

        var languages: [String: PersonalizationProfile.LanguageProfile] = [:]
        for (language, counts) in words {
            languages[language] = PersonalizationProfile.LanguageProfile(
                words: weights(counts),
                ngrams: weights(ngrams[language] ?? [:]),
                phrases: phrases[language] ?? [:],
                dictations: dictations[language] ?? 0,
                corrections: corrections[language] ?? 0)
        }
        for (language, counts) in phrases where languages[language] == nil {
            languages[language] = PersonalizationProfile.LanguageProfile(phrases: counts)
        }
        return PersonalizationProfile(entries: entries.count, languages: languages)
    }

    /// Weight every word by how often it appears, relative to the busiest one.
    private static func weights(_ counts: [String: Int]) -> [String: Double] {
        guard let top = counts.values.max(), top > 0 else { return [:] }
        return counts.mapValues { Double($0) / Double(top) }
    }

    /// One word, with the case it had in the text.
    private struct Token {
        let text: String
        let capitalized: Bool
    }

    /// Split text into words the way the vocabulary does: letters only, one
    /// letter per token for Spanish, and the apostrophe stays inside an
    /// English word.
    private static func tokens(in text: String, language: Language) -> [Token] {
        let english = language == .english
        let alphabet = "abcdefghijklmnopqrstuvwxyz" + (english ? "" : "áéíóúüñ")
        var result: [Token] = []
        var current = ""
        var capitalized = false

        func flush() {
            guard !current.isEmpty else { return }
            var word = current
            if english { word = word.folding(options: .diacriticInsensitive, locale: nil) }
            result.append(Token(text: word, capitalized: capitalized))
            current = ""
        }

        for var character in text {
            if character == "\u{2019}" { character = "'" }
            let lower = character.lowercased().first ?? character
            if alphabet.contains(lower) {
                if current.isEmpty { capitalized = character.isUppercase }
                current.append(lower)
            } else if english && character == "'" && !current.isEmpty {
                current.append("'")
            } else {
                flush()
            }
        }
        flush()
        return result
    }

    /// True when `wanted` appears in `text` in order and without a gap.
    private static func contains(_ text: [String], _ wanted: [String]) -> Bool {
        guard !wanted.isEmpty, wanted.count <= text.count else { return false }
        for start in 0...(text.count - wanted.count) where Array(text[start..<start + wanted.count]) == wanted {
            return true
        }
        return false
    }
}

/// The vocabulary of one model, with the token ids the helper expects.
nonisolated struct ProfileVocabulary {
    let ids: [String: Int]
    let longest: Int

    init(url: URL, language: Language) throws {
        let tokens = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
        var ids: [String: Int] = [:]
        for (index, token) in tokens.enumerated() {
            ids[token == "<space>" ? " " : String(token)] = index
        }
        self.ids = ids
        longest = language == .english ? tokens.map(\.count).max() ?? 1 : 1
    }

    /// Split a word into token ids with the same greedy rule the saved
    /// phrases use. Returns nil when the vocabulary cannot spell the word.
    func segments(of word: String, language: Language) -> [Int]? {
        let text = language == .english ? "\u{2581}" + word.uppercased() : word
        var rest = text[...]
        var result: [Int] = []
        while !rest.isEmpty {
            var prefix = rest.prefix(longest)
            while !prefix.isEmpty && ids[String(prefix)] == nil { prefix = prefix.dropLast() }
            guard let id = ids[String(prefix)] else { return nil }
            result.append(id)
            rest = rest.dropFirst(prefix.count)
        }
        return result
    }
}

nonisolated extension PersonalizationProfile {
    /// The bonuses the helper needs, in the header form the pipe already
    /// uses: one line per token id, then a blank line.
    ///
    /// The decoder can only bias one token, so a word goes to the token that
    /// opens it. Word pairs feed the same tokens: the decoder sees tokens,
    /// not phrases.
    func bonusHeader(language: Language, vocabulary: URL) throws -> Data {
        guard let profile = languages[language.rawValue], !profile.words.isEmpty else { return Data() }
        let vocabulary = try ProfileVocabulary(url: vocabulary, language: language)
        var merged = profile.words
        for (pair, weight) in profile.ngrams {
            for word in pair.split(separator: " ") {
                merged[String(word), default: 0] = max(merged[String(word), default: 0], weight)
            }
        }
        var bonuses: [Int: Int] = [:]
        let ranked = merged.sorted { $0.value == $1.value ? $0.key < $1.key : $0.value > $1.value }
        for (word, weight) in ranked.prefix(64) {
            guard let ids = vocabulary.segments(of: word, language: language), let first = ids.first
            else { continue }
            let permille = min(1000, max(0, Int((weight * 1000).rounded())))
            if permille > 0 { bonuses[first] = max(bonuses[first] ?? 0, permille) }
        }
        guard !bonuses.isEmpty else { return Data() }
        var header = ""
        for id in bonuses.keys.sorted() {
            header += "\(id) \(bonuses[id]!)\n"
        }
        return Data((header + "\n").utf8)
    }
}

/// Reads and writes the profile in Application Support. The profile only
/// exists while the user allows learning from the history.
@MainActor
final class Personalization {
    private let history: History
    private let folder: URL

    init(history: History, support: URL = .applicationSupportDirectory) {
        self.history = history
        folder = support.appending(path: "Comilla")
    }

    private var file: URL { folder.appending(path: "profile.json") }

    /// Rebuild the profile from the history and store it. Returns nil, and
    /// writes nothing, when the user does not allow learning.
    func profile() -> PersonalizationProfile? {
        guard history.mayLearn else { return nil }
        let built = PersonalizationBuilder.build(entries: history.entries(),
                                                 savedPhrases: savedPhrases())
        try? store(built)
        return built
    }

    /// The profile as it was left by the last rebuild.
    func stored() -> PersonalizationProfile? {
        guard let data = try? Data(contentsOf: file) else { return nil }
        return try? JSONDecoder().decode(PersonalizationProfile.self, from: data)
    }

    /// The decoder bonus for one language, in the header form the pipe uses.
    ///
    /// It stays empty when the user does not allow learning from the history,
    /// and when the profile has nothing to say. An empty header means the
    /// decoder runs exactly as it did before.
    func bonusHeader(language: Language, vocabulary: URL) -> Data {
        guard history.mayLearn, let profile = profile() else { return Data() }
        return (try? profile.bonusHeader(language: language, vocabulary: vocabulary)) ?? Data()
    }

    /// Forget the profile. The history reset calls this too.
    func reset() {
        try? FileManager.default.removeItem(at: file)
    }

    func store(_ profile: PersonalizationProfile) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(profile)
        let files = FileManager.default
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        try data.write(to: file, options: .atomic)
        try? files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }

    /// The saved phrases of every installed language.
    private func savedPhrases() -> [String: [String]] {
        var result: [String: [String]] = [:]
        for language in Language.allCases {
            let phrases = Phrases(language)
            if !phrases.lines.isEmpty { result[language.rawValue] = phrases.lines }
        }
        return result
    }
}
