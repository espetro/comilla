// Movie file -> raw 88x88 grayscale mouth crops, using the app's own MouthTracker.
//
// The crops are exactly what Sources/Comilla feeds the model: 25 fps, 88x88, upright and
// unmirrored, one byte per pixel. The regression script normalises them.
//
//     swiftc -O -parse-as-library Sources/Comilla/MouthTracker.swift ops/onnx/crop.swift -o crop

import AVFoundation
import CoreVideo

@main
struct Crop {
    static func main() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count == 3 else {
            FileHandle.standardError.write(Data("usage: crop <movie> <out.gray>\n".utf8))
            exit(2)
        }
        let asset = AVURLAsset(url: URL(fileURLWithPath: arguments[1]))
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            FileHandle.standardError.write(Data("no video track\n".utf8))
            exit(1)
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        ])
        reader.add(output)
        reader.startReading()

        let tracker = MouthTracker()
        var pixels = Data()
        var frames = 0
        while let sample = output.copyNextSampleBuffer() {
            guard let image = CMSampleBufferGetImageBuffer(sample) else { continue }
            let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            guard let mouth = tracker.frame(image, time: time) else { continue }
            pixels.append(mouth.pixels)
            frames += 1
            if frames >= 400 { break }
        }
        guard reader.status != .failed, frames > 0 else {
            FileHandle.standardError.write(Data("no mouth crops found\n".utf8))
            exit(1)
        }
        try pixels.write(to: URL(fileURLWithPath: arguments[2]))
        print("\(arguments[2]): \(frames) frames")
    }
}
