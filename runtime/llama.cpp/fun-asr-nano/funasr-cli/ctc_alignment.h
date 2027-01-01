#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace nano_ctc {

struct span {
    int first, end; // half-open frame interval
};

// Scores are [frames, 1 + target.size()]. Column zero is blank, followed
// by one column per target position. Repeated labels share the same scores.
// Per-frame log-softmax constants cancel when comparing complete paths.
inline std::vector<span> align(const std::vector<int32_t>& target,
                               const std::vector<float>& scores, int frames) {
    if (target.empty() || frames < 1 || target.size() > size_t(frames) ||
        scores.size() != size_t(frames) * (target.size() + 1)) return {};
    const int n = int(target.size());
    const int states = 2 * n + 1; // blank, label 0, blank, label 1, ..., blank
    const float off = -std::numeric_limits<float>::infinity();
    std::vector<float> prev(states, off), next(states);
    std::vector<uint8_t> back(size_t(frames) * states);
    prev[0] = 0;
    for (int t = 0; t < frames; ++t) {
        for (int s = 0; s < states; ++s) {
            int from = s;
            if (s && prev[s - 1] > prev[from]) from = s - 1;
            // Equal adjacent labels need an intervening blank.
            if ((s & 1) && s > 1 && target[s / 2] != target[s / 2 - 1] &&
                prev[s - 2] > prev[from]) from = s - 2;
            const int column = (s & 1) ? 1 + s / 2 : 0;
            const float value = scores[size_t(t) * (n + 1) + column];
            if (!std::isfinite(value)) return {};
            next[s] = prev[from] + value;
            back[size_t(t) * states + s] = uint8_t(s - from);
        }
        next.swap(prev);
    }

    int state = prev[2 * n] > prev[2 * n - 1] ? 2 * n : 2 * n - 1;
    if (!std::isfinite(prev[state])) return {};
    std::vector<span> result(n, {frames, 0});
    for (int t = frames - 1; t >= 0; --t) {
        if (state & 1) {
            auto& part = result[state / 2];
            part.first = t;
            if (!part.end) part.end = t + 1;
        }
        state -= back[size_t(t) * states + state];
    }
    return result;
}

struct stamp {
    std::string text;
    int64_t start_ms, end_ms;
};

// An early generation limit can cut a multibyte character in half.
inline bool valid_utf8(const std::string& text) {
    for (size_t i = 0; i < text.size();) {
        const uint8_t c = text[i++];
        if (c < 0x80) continue;
        if (c < 0xc2 || c > 0xf4) return false;
        const size_t count = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (i + count > text.size()) return false;
        const uint8_t first = text[i];
        if ((c == 0xe0 && first < 0xa0) || (c == 0xed && first >= 0xa0) ||
            (c == 0xf0 && first < 0x90) || (c == 0xf4 && first >= 0x90)) return false;
        for (size_t j = 0; j < count; ++j)
            if ((uint8_t(text[i++]) & 0xc0) != 0x80) return false;
    }
    return true;
}

inline bool punctuation(const std::string& text) {
    static const std::string marks = "。！？，、；：.,!?;:";
    for (size_t i = 0; i < text.size();) {
        const size_t width = uint8_t(text[i]) < 128 ? 1 : 3;
        if (i + width > text.size() || marks.find(text.substr(i, width)) == std::string::npos)
            return false;
        i += width;
    }
    return !text.empty();
}

// A tokenizer piece can end inside a UTF-8 character. Never emit that
// fragment as a JSON string. Join adjacent pieces up to the next boundary.
inline bool append(std::vector<stamp>& out, const std::vector<std::string>& pieces,
                   const std::vector<span>& times, int64_t start_ms, int64_t end_ms) {
    if (pieces.empty() || pieces.size() != times.size()) return false;
    const size_t base = out.size();
    size_t previous = base;
    bool have_word = false;
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].empty()) return false;
        const int64_t first = std::min(end_ms, start_ms + 60 * times[i].first);
        const int64_t end = std::min(end_ms, start_ms + 60 * times[i].end);
        if ((uint8_t(pieces[i][0]) & 0xc0) == 0x80) {
            if (out.size() == base) return false;
            out.back().text += pieces[i];
            out.back().end_ms = end;
        } else {
            out.push_back({pieces[i], first, end});
        }
    }
    // Match the native Nano convention for internal sentence marks.
    for (size_t i = base; i < out.size(); ++i) {
        if (punctuation(out[i].text)) continue;
        if (have_word) {
            for (size_t j = previous + 1; j < i; ++j)
                out[j].start_ms = out[j].end_ms = out[previous].end_ms;
        }
        previous = i;
        have_word = true;
    }
    return true;
}

inline std::string quote(const std::string& s) {
    std::string result = "\"";
    const char* hex = "0123456789abcdef";
    for (const unsigned char c : s) {
        if (c < 32) {
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') result += '\\';
            result += c;
        }
    }
    return result + "\"";
}
} // namespace nano_ctc
