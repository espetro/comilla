import Foundation
import Testing
@testable import Comilla

struct ProtocolTests {
    @Test func headerIsMagicCMLPAndVersion2LittleEndian() {
        #expect(LipreadProtocol.header == Data([0x43, 0x4D, 0x4C, 0x50, 0x02, 0x00]))
        #expect(String(bytes: LipreadProtocol.magic, encoding: .ascii) == "CMLP")
        #expect(LipreadProtocol.version == 2)
        #expect(LipreadProtocol.mouthSide == 88)
        #expect(LipreadProtocol.maxFrames == 400)
    }

    @Test func draftUsesTheHighBitOfTheFrameCount() {
        #expect(LipreadProtocol.framePrefix(count: 25, draft: false) == Data([25, 0, 0, 0]))
        #expect(LipreadProtocol.framePrefix(count: 25, draft: true) == Data([25, 0, 0, 0x80]))
        #expect(LipreadProtocol.framePrefix(count: 400, draft: false) == Data([0x90, 0x01, 0, 0]))
    }

    @Test func stderrRingKeepsTheNewestBytes() {
        let ring = StderrRing(capacity: 8)
        ring.append(Data("abcdefghij".utf8))
        #expect(ring.text == "cdefghij")
        ring.append(Data("XYZ".utf8))
        #expect(ring.text == "fghijXYZ")
    }

    @Test func emptyChunksDoNotChangeTheRing() {
        let ring = StderrRing(capacity: 16)
        ring.append(Data())
        #expect(ring.text.isEmpty)
        ring.append(Data("ok".utf8))
        ring.append(Data())
        #expect(ring.text == "ok")
    }

    @Test func ringCapturesProcessStderrWithoutTouchingStdout() async throws {
        let process = Process()
        process.executableURL = URL(filePath: "/bin/sh")
        process.arguments = ["-c", "printf 'diag\\n' >&2; printf 'out\\n'"]
        let output = Pipe()
        process.standardOutput = output
        let ring = StderrRing()
        ring.attach(to: process)
        try process.run()
        process.waitUntilExit()
        let stdout = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(stdout == "out\n")
        for _ in 0..<50 where !ring.text.contains("diag") {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(ring.text.contains("diag"))
        ring.detach()
    }
}