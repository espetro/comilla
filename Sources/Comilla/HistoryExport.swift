import Foundation

/// Versioned, local-only dump of the opt-in history store toward the M3
/// training chain. Text metadata only: no video, frames, pixels or audio.
///
/// The bundle is not trainable. History never stores crops, and uncorrected
/// text is output of a research-only model. Crop pairs need a future opt-in
/// video-capture feature.
nonisolated enum DatasetExport {
    static let schemaVersion = 1
    static let provenanceID = "User-captured pairs (B5/M4 flywheel + future consented video capture)"
    static let checkpointLabel = "research-only"
    static let cropStatusNoCrops = "no_crops"
    static let labelsCSV = "labels/train.csv"
    static let noCropsNote = """
        Crop pairs require a future opt-in video-capture feature that does not exist. \
        History stores no video. Every row is flagged no_crops.
        """
    static let notTrainableReason = """
        History stores no video, and uncorrected text is output of a research-only model.
        """

    enum Failure: Error, Equatable {
        case historyDisabled
        case destinationExists
    }

    /// Folder name written inside the directory the Settings picker returns.
    static let bundleFolderName = "Comilla Dataset"

    static func bundleURL(in parent: URL) -> URL {
        parent.appending(path: bundleFolderName, directoryHint: .isDirectory)
    }

    static func userMessage(for failure: Failure) -> String {
        switch failure {
        case .historyDisabled:
            return "Turn on Record history first. Export copies stored text, so recording has to be on."
        case .destinationExists:
            return "A Comilla Dataset folder is already in that location. Choose a different folder."
        }
    }

    static func successMessage(entries: Int, path: String) -> String {
        let noun = entries == 1 ? "entry" : "entries"
        return "Exported \(entries) \(noun) to \(path)."
    }

    struct Manifest: Codable, Equatable {
        var schemaVersion: Int
        var exportedAt: Date
        var counts: Counts
        var dateRange: DateRange?
        var consent: Consent
        var provenance: Provenance
        var crops: Crops

        enum CodingKeys: String, CodingKey {
            case schemaVersion = "schema_version"
            case exportedAt = "exported_at"
            case counts
            case dateRange = "date_range"
            case consent, provenance, crops
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(schemaVersion, forKey: .schemaVersion)
            try container.encode(exportedAt, forKey: .exportedAt)
            try container.encode(counts, forKey: .counts)
            try container.encode(dateRange, forKey: .dateRange)
            try container.encode(consent, forKey: .consent)
            try container.encode(provenance, forKey: .provenance)
            try container.encode(crops, forKey: .crops)
        }

        struct Counts: Codable, Equatable {
            var entries: Int
            var corrected: Int
            var noCrops: Int
            var withCrops: Int

            enum CodingKeys: String, CodingKey {
                case entries, corrected
                case noCrops = "no_crops"
                case withCrops = "with_crops"
            }
        }

        struct DateRange: Codable, Equatable {
            var earliest: Date
            var latest: Date
        }

        struct Consent: Codable, Equatable {
            var historyEnabled: Bool
            var learnFromHistory: Bool
            var videoCapture: Bool
            var localOnly: Bool

            enum CodingKeys: String, CodingKey {
                case historyEnabled = "history_enabled"
                case learnFromHistory = "learn_from_history"
                case videoCapture = "video_capture"
                case localOnly = "local_only"
            }
        }

        struct Provenance: Codable, Equatable {
            var checkpointLabel: String
            var trainable: Bool
            var reason: String
            var registerId: String

            enum CodingKeys: String, CodingKey {
                case checkpointLabel = "checkpoint_label"
                case trainable, reason
                case registerId = "register_id"
            }
        }

        struct Crops: Codable, Equatable {
            var status: String
            var note: String
            var labelsCsv: String
            var labelsFormat: String
            var labelsRows: Int

            enum CodingKeys: String, CodingKey {
                case status, note
                case labelsCsv = "labels_csv"
                case labelsFormat = "labels_format"
                case labelsRows = "labels_rows"
            }
        }
    }

    /// One history dictation as a training-oriented row. `duration_ms` is
    /// always null: the store has decode latency, not utterance length.
    struct Row: Codable, Equatable {
        var id: UUID
        var ts: Date
        var language: String
        var original: String
        var corrected: String?
        var latencyMs: Int
        var durationMs: Int?
        var modelId: String
        var cropStatus: String
        var labelSource: String
        var transcript: String
        var videoPath: String?
        var speakerId: String?
        var split: String?
        var license: String
        var provenanceId: String
        var missingFields: [String]

        enum CodingKeys: String, CodingKey {
            case id, ts, language, original, corrected, split, license, transcript
            case latencyMs = "latency_ms"
            case durationMs = "duration_ms"
            case modelId = "model_id"
            case cropStatus = "crop_status"
            case labelSource = "label_source"
            case videoPath = "video_path"
            case speakerId = "speaker_id"
            case provenanceId = "provenance_id"
            case missingFields = "missing_fields"
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(id, forKey: .id)
            try container.encode(ts, forKey: .ts)
            try container.encode(language, forKey: .language)
            try container.encode(original, forKey: .original)
            try container.encode(corrected, forKey: .corrected)
            try container.encode(latencyMs, forKey: .latencyMs)
            try container.encode(durationMs, forKey: .durationMs)
            try container.encode(modelId, forKey: .modelId)
            try container.encode(cropStatus, forKey: .cropStatus)
            try container.encode(labelSource, forKey: .labelSource)
            try container.encode(transcript, forKey: .transcript)
            try container.encode(videoPath, forKey: .videoPath)
            try container.encode(speakerId, forKey: .speakerId)
            try container.encode(split, forKey: .split)
            try container.encode(license, forKey: .license)
            try container.encode(provenanceId, forKey: .provenanceId)
            try container.encode(missingFields, forKey: .missingFields)
        }
    }

    /// Last occurrence of `from` is replaced, matching the Python exporter.
    static func apply(_ corrections: [History.Correction], to text: String) -> (text: String, changed: Bool) {
        var text = text
        var changed = false
        for correction in corrections {
            guard correction.from != correction.to else { continue }
            guard let range = text.range(of: correction.from, options: .backwards) else { continue }
            text.replaceSubrange(range, with: correction.to)
            changed = true
        }
        return (text, changed)
    }

    static func row(from entry: History.Entry, speakerID: String?) -> Row {
        let applied = apply(entry.corrections, to: entry.finalText)
        let missing = ["video_path", "speaker_id", "split", "duration_ms"].filter { field in
            switch field {
            case "speaker_id": speakerID == nil || speakerID?.isEmpty == true
            default: true
            }
        }
        return Row(
            id: entry.id, ts: entry.ts, language: entry.language,
            original: entry.finalText, corrected: applied.changed ? applied.text : nil,
            latencyMs: entry.latencyMs, durationMs: nil, modelId: entry.modelVersion,
            cropStatus: cropStatusNoCrops,
            labelSource: applied.changed ? "user_corrected" : "model_output",
            transcript: applied.text, videoPath: nil, speakerId: speakerID, split: nil,
            license: "user-owned", provenanceId: provenanceID, missingFields: missing
        )
    }

    static func write(entries: [History.Entry], learns: Bool, speakerID: String?,
                      to directory: URL, now: Date) throws -> Manifest {
        let files = FileManager.default
        if files.fileExists(atPath: directory.path) { throw Failure.destinationExists }
        try files.createDirectory(at: directory, withIntermediateDirectories: true,
                                  attributes: [.posixPermissions: 0o700])
        let labels = directory.appending(path: "labels")
        try files.createDirectory(at: labels, withIntermediateDirectories: false,
                                  attributes: [.posixPermissions: 0o700])

        let rows = entries.map { row(from: $0, speakerID: speakerID) }
        let corrected = rows.filter { $0.labelSource == "user_corrected" }.count
        let dates = rows.map(\.ts)
        let manifest = Manifest(
            schemaVersion: schemaVersion, exportedAt: now,
            counts: .init(entries: rows.count, corrected: corrected,
                          noCrops: rows.count, withCrops: 0),
            dateRange: dates.isEmpty ? nil : .init(earliest: dates.min()!, latest: dates.max()!),
            consent: .init(historyEnabled: true, learnFromHistory: learns,
                           videoCapture: false, localOnly: true),
            provenance: .init(checkpointLabel: checkpointLabel, trainable: false,
                              reason: notTrainableReason, registerId: provenanceID),
            crops: .init(status: cropStatusNoCrops, note: noCropsNote,
                         labelsCsv: labelsCSV,
                         labelsFormat: "dataset,rel_path,input_length,token_id_str",
                         labelsRows: 0)
        )

        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try writePrivate(try encoder.encode(manifest), to: directory.appending(path: "manifest.json"))

        encoder.outputFormatting = .sortedKeys
        var jsonl = Data()
        for row in rows {
            jsonl.append(try encoder.encode(row))
            jsonl.append(UInt8(ascii: "\n"))
        }
        try writePrivate(jsonl, to: directory.appending(path: "entries.jsonl"))
        // No crop pairs exist, so the auto_avsr labels CSV has no rows.
        try writePrivate(Data(), to: labels.appending(path: "train.csv"))
        return manifest
    }

    private static func writePrivate(_ data: Data, to url: URL) throws {
        let files = FileManager.default
        guard files.createFile(atPath: url.path, contents: data,
                               attributes: [.posixPermissions: 0o600])
        else { throw CocoaError(.fileWriteUnknown) }
    }
}

extension History {
    /// Writes a versioned export bundle next to nothing already on disk.
    /// Refuses if recording is off, even when leftover `history.jsonl` exists.
    @discardableResult
    func export(to directory: URL, speakerID: String? = nil, now: Date = .now) throws -> DatasetExport.Manifest {
        guard enabled else { throw DatasetExport.Failure.historyDisabled }
        return try DatasetExport.write(entries: entries(), learns: learns, speakerID: speakerID,
                                       to: directory, now: now)
    }

    /// Settings export after the user picks a parent folder. Cancellation never
    /// reaches here. The returned string is the status line under the button.
    func exportDataset(into parent: URL) -> String {
        let dest = DatasetExport.bundleURL(in: parent)
        do {
            let manifest = try export(to: dest)
            return DatasetExport.successMessage(entries: manifest.counts.entries, path: dest.path)
        } catch let failure as DatasetExport.Failure {
            return DatasetExport.userMessage(for: failure)
        } catch {
            return error.localizedDescription
        }
    }
}
