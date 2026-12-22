// Vision-side landmark and crop dump for the M2.3 offset study.
//
// Compile together with the shipped tracker so the crop path is the real code:
//
//   swiftc -O tools/offset-study/vision/main.swift Sources/Comilla/MouthTracker.swift \
//       -o .build/vision-study
//   .build/vision-study clip.mp4 out-dir
//
// The video is decoded with the same ffmpeg/ffprobe commands as
// crates/capture/src/video.rs, so both landmark paths see identical frames and
// timestamps. `detect` below mirrors MouthTracker.detect (same request, revision
// and regions) because MouthTracker does not expose its landmarks; the crops
// themselves come from the real MouthTracker.frame.

import CoreVideo
import Foundation
import Vision

let arguments = CommandLine.arguments
precondition(arguments.count == 3, "usage: vision-study <video> <out-dir>")
let video = arguments[1]
let out = URL(fileURLWithPath: arguments[2], isDirectory: true)
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

func run(_ executable: String, _ args: [String]) -> String {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = [executable] + args
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice
    try! process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return String(decoding: data, as: UTF8.self)
}

// Frame timestamps, the same ffprobe query video.rs uses.
let probe = run("ffprobe", [
    "-v", "error", "-select_streams", "v:0",
    "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", video,
])
let times = probe.split(separator: "\n").compactMap { line -> Double? in
    let first = line.split(separator: ",").first?.trimmingCharacters(in: .whitespaces) ?? ""
    return Double(first)
}

// The same ffmpeg PPM stream video.rs reads.
let ffmpeg = Process()
ffmpeg.executableURL = URL(fileURLWithPath: "/usr/bin/env")
ffmpeg.arguments = [
    "ffmpeg", "-v", "error", "-i", video,
    "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
    "-c:v", "ppm", "-f", "image2pipe", "-",
]
let stdout = Pipe()
let stderrPipe = Pipe()
ffmpeg.standardOutput = stdout
ffmpeg.standardError = stderrPipe
try ffmpeg.run()
let reader = stdout.fileHandleForReading

func readExact(_ count: Int) -> Data? {
    var data = Data()
    data.reserveCapacity(count)
    while data.count < count {
        let chunk = reader.readData(ofLength: count - data.count)
        if chunk.isEmpty { return data.isEmpty ? nil : data }
        data.append(chunk)
    }
    return data
}

// PPM header tokens: "P6", "<w> <h>", "255", skipping whitespace and comments.
func nextToken() -> String? {
    var token = Data()
    while true {
        guard let byte = readExact(1)?.first else { return token.isEmpty ? nil : String(decoding: token, as: UTF8.self) }
        if byte == UInt8(ascii: "#") {
            while let b = readExact(1)?.first, b != UInt8(ascii: "\n") {}
        } else if byte == UInt8(ascii: " ") || byte == UInt8(ascii: "\t") || byte == UInt8(ascii: "\n") || byte == UInt8(ascii: "\r") {
            if !token.isEmpty { return String(decoding: token, as: UTF8.self) }
        } else {
            token.append(byte)
        }
    }
}

func pixelBuffer(width: Int, height: Int, rgb: Data) -> CVPixelBuffer? {
    var buffer: CVPixelBuffer?
    guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &buffer) == kCVReturnSuccess,
          let buffer else { return nil }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    rgb.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: UInt8.self)
        for y in 0..<height {
            for x in 0..<width {
                let s = (y * width + x) * 3
                let d = base + y * stride + x * 4
                d[0] = src[s + 2]
                d[1] = src[s + 1]
                d[2] = src[s]
                d[3] = 255
            }
        }
    }
    return buffer
}

// MARK: - Landmark dump (mirrors MouthTracker.detect)

struct Dump {
    var state = "None"
    var centroids: [(Double, Double)] = []
    var anchors: [SIMD2<Double>] = []
}

let request = VNDetectFaceLandmarksRequest()
request.revision = VNDetectFaceLandmarksRequestRevision3

func detect(_ pixelBuffer: CVPixelBuffer) -> Dump {
    var dump = Dump()
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up)
    guard let _ = try? handler.perform([request]),
          request.results?.count == 1, let observation = request.results?.first,
          let landmarks = observation.landmarks,
          let eyeA = landmarks.leftEye, let eyeB = landmarks.rightEye,
          let outer = landmarks.outerLips, let inner = landmarks.innerLips
    else { return dump }

    let size = CGSize(width: width, height: height)
    func points(_ region: VNFaceLandmarkRegion2D) -> [SIMD2<Double>] {
        region.pointsInImage(imageSize: size).map { [Double($0.x), Double(height) - Double($0.y)] }
    }
    let outerPoints = points(outer), innerPoints = points(inner)
    guard outerPoints.count >= 2, innerPoints.count >= 2 else { return dump }

    let eyeAPoints = points(eyeA), eyeBPoints = points(eyeB)
    func mean(_ points: [SIMD2<Double>]) -> SIMD2<Double> {
        points.reduce(.zero, +) / Double(points.count)
    }
    let eyeACentroid = mean(eyeAPoints)
    let eyeBCentroid = mean(eyeBPoints)
    let outerCentroid = mean(outerPoints)
    let innerCentroid = mean(innerPoints)
    dump.centroids = [eyeACentroid, eyeBCentroid, outerCentroid, innerCentroid].map { ($0.x, $0.y) }
    var left = eyeACentroid, right = eyeBCentroid
    let mouth = mean(outerPoints + innerPoints)
    let cross = (right - left).x * (mouth - left).y - (right - left).y * (mouth - left).x
    if cross < 0 { swap(&left, &right) }
    let inImage = mouth.x >= 0 && mouth.y >= 0 && mouth.x <= Double(width) && mouth.y <= Double(height)
    guard inImage, simd_length(right - left) >= 1 else { return dump }
    dump.state = "Detected"
    dump.anchors = [left, right, mouth]
    return dump
}

// MARK: - Run

var landmarksCSV = "timestamp,state,eye_a_x,eye_a_y,eye_b_x,eye_b_y,outer_x,outer_y,inner_x,inner_y,left_x,left_y,right_x,right_y,mouth_x,mouth_y\n"
var cropTimesCSV = "timestamp,openness\n"
var crops = Data()
let tracker = MouthTracker()
var index = 0
var inputs = 0, faces = 0, cropCount = 0

while let magic = nextToken() {
    guard magic == "P6" else { break }
    guard let widthToken = nextToken(), let heightToken = nextToken(),
          let depth = nextToken(), depth == "255",
          let width = Int(widthToken), let height = Int(heightToken) else { break }
    guard let rgb = readExact(width * height * 3), rgb.count == width * height * 3,
          let buffer = pixelBuffer(width: width, height: height, rgb: rgb) else { break }
    let time = index < times.count ? times[index] : Double(index) / 30
    index += 1
    inputs += 1

    let dump = detect(buffer)
    var line = String(format: "%.6f,%@", time, dump.state)
    if dump.centroids.count == 4 {
        faces += 1
        for (x, y) in dump.centroids { line += String(format: ",%.3f,%.3f", x, y) }
    } else {
        line += ",,,,,,,,"
    }
    if dump.anchors.count == 3 {
        for p in dump.anchors { line += String(format: ",%.3f,%.3f", p.x, p.y) }
    } else {
        line += ",,,,,,"
    }
    landmarksCSV += line + "\n"

    if let frame = tracker.frame(buffer, time: time) {
        crops.append(frame.pixels)
        cropTimesCSV += String(format: "%.6f,%.5f\n", frame.time, frame.openness)
        cropCount += 1
    }
}
ffmpeg.terminate()
ffmpeg.waitUntilExit()
if ffmpeg.terminationStatus != 0 {
    FileHandle.standardError.write(stderrPipe.fileHandleForReading.readDataToEndOfFile())
}

try landmarksCSV.write(to: out.appendingPathComponent("landmarks.csv"), atomically: true, encoding: .utf8)
try cropTimesCSV.write(to: out.appendingPathComponent("crop_times.csv"), atomically: true, encoding: .utf8)
try crops.write(to: out.appendingPathComponent("crops.gray"))
print("input_frames=\(inputs) landmark_frames=\(faces) crops_source_frames=\(cropCount)")
