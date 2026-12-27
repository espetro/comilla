import AVFoundation
import CoreImage
import Foundation
import Testing
@testable import Comilla

/// Talking-face clip, 256x256 at 23.976 fps. Not committed; tests skip without it.
private let build = URL(filePath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .appending(path: ".build")
private let fixture = build.appending(path: "fixtures/face.mp4")
private let hasFixture = FileManager.default.fileExists(atPath: fixture.path)

/// Decodes every frame of a movie as 420f pixel buffers with their presentation times.
private func decode(_ url: URL) async throws -> [(buffer: CVPixelBuffer, time: Double)] {
    let asset = AVURLAsset(url: url)
    let track = try #require(try await asset.loadTracks(withMediaType: .video).first)
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    ])
    reader.add(output)
    #expect(reader.startReading())
    var frames: [(CVPixelBuffer, Double)] = []
    while let sample = output.copyNextSampleBuffer() {
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
        frames.append((buffer, CMSampleBufferGetPresentationTimeStamp(sample).seconds))
    }
    return frames
}

/// Renders `image` into a new BGRA buffer of the given size.
private func render(_ image: CIImage, width: Int, height: Int) throws -> CVPixelBuffer {
    var buffer: CVPixelBuffer?
    CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA,
                        [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &buffer)
    let output = try #require(buffer)
    let black = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    CIContext().render(image.composited(over: black), to: output)
    return output
}

/// Pearson correlation between two crops.
private func correlation(_ a: Data, _ b: Data) -> Double {
    let x = a.map(Double.init), y = b.map(Double.init)
    let mx = x.reduce(0, +) / Double(x.count), my = y.reduce(0, +) / Double(y.count)
    var xy = 0.0, xx = 0.0, yy = 0.0
    for (p, q) in zip(x, y) {
        xy += (p - mx) * (q - my); xx += (p - mx) * (p - mx); yy += (q - my) * (q - my)
    }
    return xy / (xx * yy).squareRoot()
}

@Suite struct MouthTrackerTests {
    @Test func blankFrameHasNoFace() throws {
        let buffer = try render(CIImage(color: .gray), width: 320, height: 240)
        #expect(MouthTracker().frame(buffer, time: 0) == nil)
    }

    @Test(.enabled(if: hasFixture)) func fixtureGivesOneCropPerFrame() async throws {
        let frames = try await decode(fixture)
        #expect(frames.count > 100)
        let tracker = MouthTracker()
        let crops = frames.map { tracker.frame($0.buffer, time: $0.time) }

        let found = crops.compactMap(\.self)
        #expect(Double(found.count) / Double(frames.count) > 0.95)
        for (crop, frame) in zip(crops, frames) {
            guard let crop else { continue }
            #expect(crop.time == frame.time)
            #expect(crop.pixels.count == 88 * 88)
            #expect((0..<1).contains(crop.openness))
        }
        // The speaker talks, so the mouth opens and closes.
        let openness = found.map(\.openness)
        #expect(openness.min()! < 0.1)
        #expect(openness.max()! > 0.3)
    }

    @Test(.enabled(if: hasFixture)) func twoFacesDoNotSelectAnotherSpeaker() async throws {
        let frames = try await decode(fixture)
        let face = CIImage(cvPixelBuffer: frames[frames.count / 2].buffer)
        let pair = face.transformed(by: .init(translationX: face.extent.width, y: 0)).composited(over: face)
        let buffer = try render(pair, width: 512, height: 256)
        #expect(MouthTracker().frame(buffer, time: 0) == nil)
    }

    @Test(.enabled(if: hasFixture)) func cropIsNormalized() async throws {
        let frames = try await decode(fixture)
        let source = frames[frames.count / 2].buffer
        func settledCrop(_ buffer: CVPixelBuffer) throws -> MouthFrame {
            let tracker = MouthTracker()
            var last: MouthFrame?
            for index in 0..<8 { last = tracker.frame(buffer, time: Double(index) / 25) }
            return try #require(last)
        }
        let reference = try settledCrop(source)

        let image = CIImage(cvPixelBuffer: source)
        let moved = image
            .transformed(by: CGAffineTransform(translationX: -128, y: -128))
            .transformed(by: CGAffineTransform(rotationAngle: 0.35).scaledBy(x: 1.6, y: 1.6))
            .transformed(by: CGAffineTransform(translationX: 300, y: 220))
        let variant = try settledCrop(try render(moved, width: 640, height: 480))

        #expect(correlation(reference.pixels, variant.pixels) > 0.85)
        #expect(abs(reference.openness - variant.openness) < 0.05)

        // A mirrored source gives a mirrored crop, so the check above is not trivial.
        let mirrored = image.transformed(by: CGAffineTransform(scaleX: -1, y: 1).translatedBy(x: -256, y: 0))
        let flipped = try settledCrop(try render(mirrored, width: 256, height: 256))
        #expect(correlation(reference.pixels, flipped.pixels) < 0.7)
    }

    @Test(.enabled(if: hasFixture)) func lostFaceResetsTrack() async throws {
        let frames = try await decode(fixture)
        let tracker = MouthTracker()
        let blank = try render(CIImage(color: .gray), width: 256, height: 256)
        #expect(tracker.frame(frames[0].buffer, time: 0) != nil)
        #expect(tracker.frame(blank, time: 0.04) == nil)
        #expect(tracker.frame(frames[1].buffer, time: 0.08) != nil)
        // Time going backwards (a restart) also starts a new track.
        #expect(tracker.frame(frames[2].buffer, time: 0) != nil)
    }
}

@MainActor @Suite struct CameraTests {
    /// Stop is safe before any start. Tests never open a real camera.
    @Test func stopWithoutStartIsNoOp() async {
        let camera = Camera()
        await camera.stop()
        await camera.stop()
    }
}

private nonisolated let checkModels = ProcessInfo.processInfo.environment["COMILLA_MODEL_TESTS"] == "1"
private let contents = build.appending(path: "Comilla.app/Contents")
private let installed = Language.installed(in: contents.appending(path: "Resources/Models"))

@Suite(.serialized, .enabled(if: checkModels), .timeLimit(.minutes(1)))
struct RecognitionTests {
    @Test func appContainsModels() {
        #expect(!installed.isEmpty)
    }

    @MainActor private func transcribe(_ language: Language, phrases: Phrases? = nil,
                                       bonus: Data = Data(),
                                       loseFocus: Bool = false) async throws -> String {
        let clip = build.appending(path: "fixtures/\(language.rawValue).mp4")
        let audio = try await AVURLAsset(url: clip).loadTracks(withMediaType: .audio)
        #expect(audio.isEmpty)
        let tracker = MouthTracker()
        let recognizer = Recognizer(language: language, phrases: phrases, bonus: bonus,
                                    contents: contents)
        var chunks = [String]()
        var partials = 0
        let live = phrases?.enabled != true
        let (reads, signal) = AsyncStream<Void>.makeStream()
        let reader = Task {
            defer { signal.finish() }
            try await recognizer.run(onDraft: { _ in signal.yield() }) { chunk, final in
                if !final {
                    partials += 1
                    if loseFocus && !chunks.isEmpty { return false }
                }
                chunks.append(chunk)
                return true
            }
        }
        defer { reader.cancel() }
        // Preserve the clip timestamps. Wait for each requested draft so
        // a slow or cold model cannot merge updates during the test.
        var next = reads.makeAsyncIterator()
        for (buffer, time) in try await decode(clip) {
            guard let frame = tracker.frame(buffer, time: time) else { continue }
            if recognizer.append(frame), live { _ = await next.next() }
        }
        if live { #expect(partials >= 2) }
        if loseFocus { #expect(chunks.count == 1) }
        recognizer.finish()
        try await reader.value
        if loseFocus { #expect(chunks.count == 2) }
        print("\(language.title) clip → \(chunks.joined(separator: " / "))")
        return chunks.joined(separator: " ")
    }

    @Test(.enabled(if: installed.contains(.english))) func englishVideo() async throws {
        let text = try await transcribe(.english).lowercased()
        #expect(text.contains("part of the paradise papers"))
        #expect(text.contains("this weekend"))
    }

    @Test(.enabled(if: installed.contains(.spanish))) func spanishVideo() async throws {
        let text = try await transcribe(.spanish).lowercased()
        #expect(text.contains("español"))
        #expect(text.contains("soy de honduras"))
    }

    /// The compiled helper must take the personalization weights and still
    /// read the clip. A light bonus must not change the reading.
    @Test(.enabled(if: installed.contains(.english))) func aPersonalizationBonusKeepsTheReading() async throws {
        var profile = PersonalizationProfile()
        profile.languages["en"] = .init(words: ["paradise": 0.05])
        let vocabulary = contents.appending(path: "Resources/Models/en.txt")
        let header = try profile.bonusHeader(language: .english, vocabulary: vocabulary)
        #expect(!header.isEmpty)
        let stock = try await transcribe(.english)
        let personalized = try await transcribe(.english, bonus: header)
        #expect(personalized.lowercased() == stock.lowercased())
    }

    @Test(.enabled(if: installed.contains(.english))) func aChangeOfFocusKeepsOnlyTheFinalUnwrittenWords() async throws {
        let text = try await transcribe(.english, loseFocus: true)
        #expect(text == "So this is part of the paradise papers that came out this weekend")
    }

    @MainActor @Test(.enabled(if: installed.contains(.english))) func aPauseSendsOneSavedPhraseAndStopSendsTheNext() async throws {
        let phrase = "So this is part of the Paradise Papers that came out this weekend."
        let list = Phrases(.english, text: phrase + "\nCall me later.", enabled: true)
        let recognizer = Recognizer(language: .english, phrases: list, contents: contents)
        let tracker = MouthTracker()
        let clip = try await decode(build.appending(path: "fixtures/en.mp4"))
        let frames = clip.compactMap { tracker.frame($0.buffer, time: $0.time) }
        let last = try #require(frames.last)
        var chunks = [String]()
        let reader = Task {
            try await recognizer.run { chunk, final in
                #expect(final)
                chunks.append(chunk)
                return true
            }
        }
        defer { reader.cancel() }
        for frame in frames { recognizer.append(frame) }
        for i in 1...40 {
            recognizer.append(MouthFrame(time: last.time + Double(i) / 25,
                                         pixels: last.pixels, openness: last.openness))
        }
        for _ in 0..<100 where chunks.isEmpty { try await Task.sleep(for: .milliseconds(50)) }
        #expect(chunks == [phrase])
        for frame in frames { recognizer.append(frame) }
        recognizer.finish()
        try await reader.value
        #expect(chunks == [phrase, phrase])
    }

    @Test func savedPhrasesKeepCapitalizationAndPunctuation() async throws {
        let english = Phrases(.english, text: """
        I'll be home this weekend.
        So this is part of the Paradise Papers that came out this weekend.
        Can I call you back later?
        """, enabled: true)
        let spanish = Phrases(.spanish, text: """
        Y estoy hablando español. Yo soy de Honduras, para los que no saben qué es Honduras.
        ¿Cuándo vienes para acá?
        Yo también estoy aprendiendo español.
        """, enabled: true)
        if installed.contains(.english) {
            #expect(try await transcribe(.english, phrases: english) == english.lines[1])
        }
        if installed.contains(.spanish) {
            #expect(try await transcribe(.spanish, phrases: spanish) == spanish.lines[0])
        }
    }

    @Test(.enabled(if: installed.contains(.english))) func unrelatedPhrasesGiveNoMatch() async {
        let unrelated = Phrases(.english, text: "It's time for lunch.\nOpen the window.", enabled: true)
        await #expect(throws: Recognizer.Failure.noMatch) {
            _ = try await transcribe(.english, phrases: unrelated)
        }
    }

    @Test func stillFaceProducesNoText() async throws {
        let clip = try await decode(fixture)
        let buffer = clip[clip.count / 2].buffer
        let tracker = MouthTracker()
        var recording = Recording()
        for i in 0..<38 {
            let frame = try #require(tracker.frame(buffer, time: Double(i) / 25))
            recording.append(frame)
        }
        #expect(recording.sequences().isEmpty)
    }
}
