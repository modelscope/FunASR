// Exercise the real VAD postprocessor using synthetic 10 ms scores at 16 kHz.
// A finished stream must not affect the next recording on the same scorer.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "e2e-vad.h"

namespace {

using Frames = std::vector<std::vector<float>>;
using Segments = std::vector<std::vector<int>>;

const int kFrames = 100;
const int kShift = 160;
const std::vector<float> waveform((kFrames - 1) * kShift + 400, 0.5f);
const Frames silence(kFrames, {0.999f, 0.001f});
const Frames speech(kFrames, {0.001f, 0.999f});

Segments Recognize(funasr::E2EVadModel &vad) {
  Segments result = vad(silence, waveform, false, true);
  const auto start = vad(speech, waveform, false, true);
  const auto end = vad(silence, waveform, true, true);
  result.insert(result.end(), start.begin(), start.end());
  result.insert(result.end(), end.begin(), end.end());
  return result;
}

}  // namespace

int main() {
  funasr::E2EVadModel fresh;
  const auto expected = Recognize(fresh);
  if (expected.size() != 2 || expected[0][0] < 0 || expected[0][1] != -1 ||
      expected[1][0] != -1 || expected[1][1] <= expected[0][0]) {
    std::fprintf(stderr, "Expected one start and one end in the reference stream\n");
    return EXIT_FAILURE;
  }

  funasr::E2EVadModel reused;
  // Reuse one second of input to advance past 2^31 samples without storing
  // hours of PCM. With stale sample counters, the next stream used to hang.
  for (int64_t samples = 0; samples <= INT32_MAX; samples += kFrames * kShift) {
    reused(silence, waveform, false, true);
  }
  reused(silence, waveform, true, true);
  std::fprintf(stderr, "Checking the next stream after 2^31 samples\n");
  if (Recognize(reused) != expected) {
    std::fprintf(stderr, "Segment timestamps changed after reusing the scorer\n");
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
