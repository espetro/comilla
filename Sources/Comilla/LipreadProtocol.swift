import Foundation

/// Framing for the lipread helper pipe. Spec: `docs/protocol.md`.
///
/// stdin starts with these six bytes. stdout is transcript lines only.
/// stderr is diagnostics; `StderrRing` holds a copy for logs.
nonisolated enum LipreadProtocol {
    static let magic = Data([0x43, 0x4D, 0x4C, 0x50]) // CMLP
    static let version: UInt16 = 2
    static let maxFrames = 400
    static let mouthSide = 88

    /// Magic plus little-endian version. Written once when the helper starts.
    static var header: Data {
        var version = Self.version.littleEndian
        return magic + withUnsafeBytes(of: &version) { Data($0) }
    }

    /// Little-endian frame count. The high bit marks a draft window.
    static func framePrefix(count: Int, draft: Bool) -> Data {
        let draftFlag: UInt32 = draft ? 1 << 31 : 0
        var value = (UInt32(count) | draftFlag).littleEndian
        return withUnsafeBytes(of: &value) { Data($0) }
    }
}

/// Last N bytes of helper stderr. The transcript path never reads this.
nonisolated final class StderrRing: @unchecked Sendable {
    static let defaultCapacity = 65_536
    let capacity: Int
    private let lock = NSLock()
    private var buffer = Data()
    private var handle: FileHandle?

    init(capacity: Int = defaultCapacity) {
        self.capacity = capacity
    }

    func append(_ data: Data) {
        guard !data.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        buffer.append(data)
        if buffer.count > capacity {
            buffer = Data(buffer.suffix(capacity))
        }
    }

    var data: Data {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }

    var text: String { String(decoding: data, as: UTF8.self) }

    func attach(to process: Process) {
        let pipe = Pipe()
        process.standardError = pipe
        let reading = pipe.fileHandleForReading
        handle = reading
        reading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            self?.append(chunk)
        }
    }

    func detach() {
        handle?.readabilityHandler = nil
        handle = nil
    }

    /// Write the captured text to the app log. Never call this on the transcript path.
    func log(context: String) {
        let captured = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !captured.isEmpty else { return }
        let line = "lipread \(context): \(captured)\n"
        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
    }
}
