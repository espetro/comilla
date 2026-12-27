#pragma once

#include <cstdint>
#include <cstring>
#include <iostream>
#include <ostream>

namespace lip {
// Lipread pipe protocol v2. Spec: docs/protocol.md
//
// The Swift helper is the only client. v1 (bare frame counts, or a
// phrases/bonus text header first) is not read. A mismatch is a protocol
// error on stderr and exit 2.
constexpr char kProtocolMagic[4] = {'C', 'M', 'L', 'P'};
constexpr uint16_t kProtocolVersion = 2;
constexpr uint32_t kDraftFlag = 1u << 31;
constexpr uint32_t kMaxFrames = 400;
constexpr int kMouthSide = 88;

struct Window {
    uint32_t frames = 0;
    bool draft = false;
};

inline bool readProtocolHeader(std::istream& in, std::ostream& diag = std::cerr) {
    char magic[4];
    if (!in.read(magic, 4)) {
        diag << "protocol: missing header\n";
        return false;
    }
    if (std::memcmp(magic, kProtocolMagic, 4) != 0) {
        diag << "protocol: expected magic CMLP\n";
        return false;
    }
    uint16_t version = 0;
    if (!in.read(reinterpret_cast<char*>(&version), sizeof(version))) {
        diag << "protocol: truncated version\n";
        return false;
    }
    if (version != kProtocolVersion) {
        diag << "protocol: unsupported version " << version << " (want " << kProtocolVersion
             << ")\n";
        return false;
    }
    return true;
}

inline bool parseFrameCount(uint32_t raw, Window& out, std::ostream& diag = std::cerr) {
    out.draft = (raw & kDraftFlag) != 0;
    out.frames = raw & ~kDraftFlag;
    if (out.frames == 0 || out.frames > kMaxFrames) {
        diag << "protocol: frame count " << out.frames << " is out of range\n";
        return false;
    }
    return true;
}
} // namespace lip
