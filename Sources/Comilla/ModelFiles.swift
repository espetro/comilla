import CryptoKit
import Foundation

/// Source builds bundle their selected models. A disk image carries only a download manifest.
nonisolated struct ModelFiles {
    let contents: URL
    let support: URL

    init(contents: URL = Bundle.main.bundleURL.appending(path: "Contents"),
         support: URL = .applicationSupportDirectory) {
        self.contents = contents
        self.support = support
    }

    static let customPreference = "useCustomEnglish"
    private var manifest: URL { contents.appending(path: "Resources/English.json") }
    private var models: URL { support.appending(path: "Comilla/Models") }
    private var custom: URL { models.appending(path: "custom-en-v1") }
    var downloadsEnglish: Bool { FileManager.default.fileExists(atPath: manifest.path) }
    var folder: URL {
        downloadsEnglish ? models.appending(path: "english-v1")
                         : contents.appending(path: "Resources/Models")
    }

    var languages: [Language] {
        let found = Language.installed(in: folder)
        return downloadsEnglish ? found.filter { $0 == .english } : found
    }

    var customName: String? {
        guard Language.installed(in: custom).contains(.english) else { return nil }
        return try? String(contentsOf: custom.appending(path: "name.txt"), encoding: .utf8)
    }

    func model(for language: Language, defaults: UserDefaults = .standard) -> URL {
        let selected = language == .english && defaults.bool(forKey: Self.customPreference) && customName != nil
        return (selected ? custom : folder).appending(path: language.rawValue)
    }

    struct Asset: Decodable, Equatable {
        let url: URL
        let sha: String

        func verify(_ file: URL) throws {
            let input = try FileHandle(forReadingFrom: file)
            defer { try? input.close() }
            var hash = SHA256()
            while let chunk = try input.read(upToCount: 1 << 20), !chunk.isEmpty {
                try Task.checkCancellation()
                hash.update(data: chunk)
            }
            guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == sha else {
                throw Failure.checksum
            }
        }
    }

    /// Download / pack stamp. Missing `runtime` and `quantization` decode as
    /// `mlx` and `fp32` so older manifests keep working. The Mac app still
    /// runs MLX until the M1.4 parity gate.
    struct Manifest: Decodable, Equatable {
        enum Runtime: String, Decodable, Equatable { case mlx, onnx }
        enum Quantization: String, Decodable, Equatable { case fp32, fp16, int8 }

        let tokens: Asset
        let weights: Asset
        let runtime: Runtime
        let quantization: Quantization

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            tokens = try container.decode(Asset.self, forKey: .tokens)
            weights = try container.decode(Asset.self, forKey: .weights)
            runtime = try container.decodeIfPresent(Runtime.self, forKey: .runtime) ?? .mlx
            quantization = try container.decodeIfPresent(Quantization.self, forKey: .quantization) ?? .fp32
        }

        private enum CodingKeys: String, CodingKey {
            case tokens, weights, runtime, quantization
        }
    }

    enum Failure: LocalizedError {
        case checksum, unavailable, conversion, incompatible

        var errorDescription: String? {
            switch self {
            case .checksum: "The download failed its integrity check. Comilla discarded the files."
            case .unavailable: "The model host is unavailable. Check your connection and try again."
            case .conversion: "Comilla could not prepare English. Check that you have 3 GB free and try again."
            case .incompatible: "Choose an English Auto-AVSR Base file that uses the default vocabulary. Your model has not changed."
            }
        }
    }

    private final class Transfer: NSObject, URLSessionTaskDelegate {
        let progress: Progress

        init(_ progress: Progress) { self.progress = progress }

        func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
            progress.addChild(task.progress, withPendingUnitCount: 95)
        }
    }

    enum Stage: String {
        case downloading = "Downloading English…"
        case checking = "Checking the download…"
        case preparing = "Preparing English…"
    }

    @concurrent
    func installEnglish(progress: Progress,
                        stage: @MainActor @Sendable (Stage) -> Void = { _ in }) async throws {
        guard downloadsEnglish else { throw Failure.unavailable }
        let plan = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifest))
        let files = FileManager.default
        let scratch = try stagingFolder()
        defer { try? files.removeItem(at: scratch) }

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        for (asset, ext) in [(plan.tokens, "txt"), (plan.weights, "safetensors")] {
            try Task.checkCancellation()
            guard asset.url.scheme == "https" else { throw Failure.unavailable }
            let transfer = ext == "safetensors" ? Transfer(progress) : nil
            let (temp, response) = try await session.download(from: asset.url, delegate: transfer)
            defer { try? files.removeItem(at: temp) }
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw Failure.unavailable }
            if ext == "safetensors" { await stage(.checking) }
            try asset.verify(temp)
            try files.moveItem(at: temp, to: scratch.appending(path: "source.\(ext)"))
        }
        await stage(.preparing)
        try await prepare(scratch)
        progress.completedUnitCount = progress.totalUnitCount
    }

    /// Work on a private copy. The user can move the original after the import.
    @concurrent
    func importEnglish(from source: URL) async throws {
        let access = source.startAccessingSecurityScopedResource()
        defer { if access { source.stopAccessingSecurityScopedResource() } }
        guard source.isFileURL, source.pathExtension.lowercased() == "safetensors",
              languages.contains(.english) else { throw Failure.incompatible }
        let info = try source.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard info.isRegularFile == true, info.isSymbolicLink == false,
              let size = info.fileSize, (9...1_073_741_824).contains(size) else { throw Failure.incompatible }
        let scratch = try stagingFolder()
        defer { try? FileManager.default.removeItem(at: scratch) }
        try Task.checkCancellation()
        try FileManager.default.copyItem(at: source, to: scratch.appending(path: "source.safetensors"))
        try await prepare(scratch, customName: source.lastPathComponent)
    }

    private func stagingFolder() throws -> URL {
        let scratch = models.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        return scratch
    }

    /// Publish the complete model only after the native helper has checked it.
    private func prepare(_ scratch: URL, customName: String? = nil) async throws {
        try Task.checkCancellation()
        let files = FileManager.default
        let ready = scratch.appending(path: "ready")
        try files.createDirectory(at: ready, withIntermediateDirectories: false)
        var args = [customName == nil ? "--pack" : "--import",
                    scratch.appending(path: "source").path, ready.appending(path: "en").path]
        if let customName {
            try customName.write(to: ready.appending(path: "name.txt"), atomically: true, encoding: .utf8)
            args.append(folder.appending(path: "en").path)
        }
        let helper = Process()
        helper.executableURL = contents.appending(path: "MacOS/lipread")
        helper.arguments = args
        try helper.run()
        await withTaskCancellationHandler {
            helper.waitUntilExit()
        } onCancel: {
            if helper.isRunning { helper.terminate() }
        }
        try Task.checkCancellation()
        guard helper.terminationStatus == 0, Language.installed(in: ready) == [.english] else {
            throw customName == nil ? Failure.conversion : Failure.incompatible
        }
        let destination = customName == nil ? folder : custom
        if files.fileExists(atPath: destination.path) {
            _ = try files.replaceItemAt(destination, withItemAt: ready)
        } else {
            try files.moveItem(at: ready, to: destination)
        }
    }
}
