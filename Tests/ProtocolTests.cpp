#include "Protocol.h"
#include <cassert>
#include <sstream>
#include <string>
#include <vector>

static std::string headerBytes(uint16_t version = lip::kProtocolVersion) {
    std::string bytes(lip::kProtocolMagic, lip::kProtocolMagic + 4);
    bytes.push_back(char(version & 0xff));
    bytes.push_back(char((version >> 8) & 0xff));
    return bytes;
}

int main() {
    // A valid v2 header is consumed and leaves the rest of the stream in place.
    {
        auto payload = headerBytes() + std::string("rest");
        std::istringstream in(payload);
        std::ostringstream diag;
        assert(lip::readProtocolHeader(in, diag));
        assert(diag.str().empty());
        std::string rest;
        in >> rest;
        assert(rest == "rest");
    }

    // Empty stdin is a missing header, not a clean EOF. The helper writes the
    // six bytes before closing; a client that sends nothing is a protocol error.
    {
        std::istringstream in("");
        std::ostringstream diag;
        assert(!lip::readProtocolHeader(in, diag));
        assert(diag.str().find("missing header") != std::string::npos);
    }

    // v1 started with a frame count or ASCII token ids. Neither is CMLP.
    {
        uint32_t frames = 25;
        std::string v1(reinterpret_cast<char*>(&frames), reinterpret_cast<char*>(&frames) + 4);
        std::istringstream in(v1);
        std::ostringstream diag;
        assert(!lip::readProtocolHeader(in, diag));
        assert(diag.str().find("expected magic CMLP") != std::string::npos);
    }
    {
        std::istringstream in("6 1000\n\n");
        std::ostringstream diag;
        assert(!lip::readProtocolHeader(in, diag));
        assert(diag.str().find("expected magic CMLP") != std::string::npos);
    }

    // A future version is refused instead of guessed.
    {
        std::istringstream in(headerBytes(3));
        std::ostringstream diag;
        assert(!lip::readProtocolHeader(in, diag));
        assert(diag.str().find("unsupported version 3") != std::string::npos);
    }

    // Four magic bytes and no version is truncated, not treated as v1.
    {
        std::istringstream in(std::string(lip::kProtocolMagic, lip::kProtocolMagic + 4));
        std::ostringstream diag;
        assert(!lip::readProtocolHeader(in, diag));
        assert(diag.str().find("truncated version") != std::string::npos);
    }

    // Frame count: the high bit marks a draft. Range is 1..=400, as before.
    {
        lip::Window window;
        std::ostringstream diag;
        assert(lip::parseFrameCount(25, window, diag));
        assert(window.frames == 25 && !window.draft);
        assert(lip::parseFrameCount(25u | lip::kDraftFlag, window, diag));
        assert(window.frames == 25 && window.draft);
        assert(!lip::parseFrameCount(0, window, diag));
        assert(!lip::parseFrameCount(401, window, diag));
        assert(diag.str().find("out of range") != std::string::npos);
    }

    // Magic bytes match the documented ASCII.
    assert(std::string(lip::kProtocolMagic, lip::kProtocolMagic + 4) == "CMLP");
    assert(lip::kProtocolVersion == 2);
    assert(lip::kMouthSide == 88);
}