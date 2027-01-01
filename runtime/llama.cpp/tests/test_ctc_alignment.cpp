// No model or llama.cpp checkout needed. Compile with any C++17 compiler.
#include "../fun-asr-nano/funasr-cli/ctc_alignment.h"

#include <cassert>

int main() {
    using namespace nano_ctc;
    assert(valid_utf8("音声 🎤"));
    assert(!valid_utf8("\xe6\xb5"));
    assert(!valid_utf8("\xc0\x80"));
    assert(!valid_utf8("\xed\xa0\x80"));
    assert(!valid_utf8("\xf4\x90\x80\x80"));
    auto x = align({7, 8}, {9,0,0, 0,9,0, 0,9,0, 0,0,9, 9,0,0}, 5);
    assert(x.size() == 2 && x[0].first == 1 && x[0].end == 3);
    assert(x[1].first == 3 && x[1].end == 4);
    assert(align({4, 4}, {0,1,1, 0,1,1}, 2).empty());
    x = align({4, 4}, {0,9,9, 9,0,0, 0,9,9}, 3);
    assert(x.size() == 2 && x[0].first == 0 && x[0].end == 1 && x[1].first == 2);
    assert(align({}, {}, 0).empty());
    assert(align({5}, {1, std::numeric_limits<float>::quiet_NaN()}, 1).empty());
    assert(align({5}, {1}, 1).empty());

    std::vector<stamp> s;
    assert(append(s, {"\xe6\xb5", "\xb7", "，", "A", "。"},
                  {{0,1}, {1,2}, {3,4}, {5,6}, {7,8}}, 1100, 1560));
    assert(s.size() == 4 && s[0].text == "海" && s[0].start_ms == 1100 && s[0].end_ms == 1220);
    assert(s[1].start_ms == 1220 && s[1].end_ms == 1220);
    assert(s[2].text == "A" && s[2].start_ms == 1400 && s[3].end_ms == 1560);
    assert(append(s, {"B"}, {{0,1}}, 2200, 2300));
    assert(s[3].end_ms == 1560 && s[4].start_ms == 2200);
    assert(quote("汉字\n\"\\") == "\"汉字\\u000a\\\"\\\\\"");
}
