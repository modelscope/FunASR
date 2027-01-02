#include "resample.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  using funasr::LinearResample;
  // A single phase (integer decimation), 160 phases and upsampling.
  for (int rate : {48000, 44100, 8000}) {
    const float cutoff = 0.495 * std::min(rate, 16000);
    LinearResample resampler(rate, 16000, cutoff, 6);
    std::vector<float> input(1597);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = (static_cast<int>((i * 31) % 89) - 44) / 64.0f;
    }

    std::vector<float> whole, chunk, streamed;
    resampler.Resample(input.data(), input.size(), true, &whole);
    if (whole.size() != (input.size() * 16000 + rate - 1) / rate) {
      std::cerr << "Unexpected output length at " << rate << " Hz\n";
      return 1;
    }

    // Resume mid-unit, cross a wrap and flush the tail without new input.
    size_t offset = 0;
    for (int size : {1, 7, 119, 2, 441, 1027}) {
      resampler.Resample(input.data() + offset, size, false, &chunk);
      streamed.insert(streamed.end(), chunk.begin(), chunk.end());
      offset += size;
    }
    resampler.Resample(nullptr, 0, true, &chunk);
    streamed.insert(streamed.end(), chunk.begin(), chunk.end());
    if (streamed.size() != whole.size()) {
      std::cerr << "Unexpected chunked length at " << rate << " Hz\n";
      return 1;
    }
    for (size_t i = 0; i < whole.size(); ++i) {
      // Targets with FMA may contract edge and interior taps differently.
      if (!(std::abs(streamed[i] - whole[i]) <= 1e-6f)) {
        std::cerr << "Mismatch at " << rate << " Hz, sample " << i << '\n';
        return 1;
      }
    }
  }
  return 0;
}
