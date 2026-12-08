// Checks that Audio::Split slices all_samples correctly once the absolute
// sample position of a long online session passes INT32_MAX (2^31 samples,
// about 37 h 17 m at 16 kHz).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "funasrruntime.h"
#include "audio.h"
#include "vad-model.h"

namespace {

class StubVad : public funasr::VadModel {
 public:
  void InitVad(const std::string &, const std::string &, const std::string &, int) override {}
  std::vector<std::vector<int>> Infer(std::vector<float> &, bool) override { return segments; }
  int GetVadSampleRate() override { return 16000; }
  std::vector<std::vector<int>> segments;
};

int failures = 0;

void Check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

// PCM16 test signal where the value at index i is unique within the buffer.
std::vector<int16_t> MakePcm(int n) {
  std::vector<int16_t> pcm(n);
  for (int i = 0; i < n; ++i) {
    pcm[i] = static_cast<int16_t>(i % 30011 - 15000);
  }
  return pcm;
}

bool FrameMatches(const funasr::AudioFrame *frame, const std::vector<int16_t> &pcm,
                  int64_t first, int len) {
  if (frame == nullptr || frame->len != len || frame->data == nullptr) {
    return false;
  }
  for (int i = 0; i < len; ++i) {
    if (frame->data[i] != static_cast<float>(pcm[first + i])) {
      return false;
    }
  }
  return true;
}

// Audio that has been streaming for `start_ms` and receives `pcm` next.
// The cut offsets below are in ms from the start of the session.
struct Session {
  explicit Session(int64_t start_ms) : audio(0) {
    audio.speech_end = static_cast<int>(start_ms);
    audio.offset = start_ms * audio.seg_sample;
  }
  void Feed(const std::vector<int16_t> &pcm) {
    int32_t rate = 16000;
    audio.LoadPcmwavOnline(reinterpret_cast<const char *>(pcm.data()),
                           static_cast<int>(pcm.size() * sizeof(int16_t)), &rate);
  }
  funasr::Audio audio;
  StubVad vad;
};

// 2^31 / 16 = 134217728 ms is where start/end in samples stop fitting an int.
const int64_t kWrapMs = 134217728;

void SegmentWithStartAndEnd() {
  const int64_t base_ms = kWrapMs - 1000;
  Session s(base_ms);
  std::vector<int16_t> pcm = MakePcm(16000 * 4);
  s.Feed(pcm);
  // 1.5 s to 3.5 s into the chunk, past the wrap point.
  s.vad.segments = {{static_cast<int>(base_ms + 1500), static_cast<int>(base_ms + 3500)}};
  s.audio.Split(&s.vad, 9600, false, ASR_TWO_PASS);

  const int64_t first = 1500 * 16;
  const int len = 2000 * 16;
  funasr::AudioFrame *online = nullptr;
  funasr::AudioFrame *offline = nullptr;
  Check(s.audio.FetchChunck(online) == 1 && FrameMatches(online, pcm, first, len),
        "start and end: online frame past 2^31 samples");
  Check(s.audio.FetchTpass(offline) == 1 && FrameMatches(offline, pcm, first, len),
        "start and end: offline frame past 2^31 samples");
  delete online;
  delete offline;
}

void SegmentStartThenEnd() {
  const int64_t base_ms = kWrapMs - 1000;
  Session s(base_ms);
  std::vector<int16_t> pcm = MakePcm(16000 * 4);
  s.Feed(pcm);
  // Speech starts 1.5 s in, past the wrap point, and has not ended yet.
  s.vad.segments = {{static_cast<int>(base_ms + 1500), -1}};
  s.audio.Split(&s.vad, 9600, false, ASR_TWO_PASS);

  funasr::AudioFrame *online = nullptr;
  Check(s.audio.FetchChunck(online) == 1 && FrameMatches(online, pcm, 1500 * 16, 9600),
        "start only: online chunk past 2^31 samples");
  delete online;

  // The next chunk closes the segment 3.5 s in.
  std::vector<int16_t> next = MakePcm(16000);
  s.Feed(next);
  s.vad.segments = {{-1, static_cast<int>(base_ms + 4000 + 500)}};
  s.audio.Split(&s.vad, 9600, true, ASR_TWO_PASS);

  // The offline frame spans the whole utterance, from 1.5 s to the 4.5 s end.
  std::vector<int16_t> all(pcm);
  all.insert(all.end(), next.begin(), next.end());
  funasr::AudioFrame *offline = nullptr;
  Check(s.audio.FetchTpass(offline) == 1 && FrameMatches(offline, all, 1500 * 16, 3000 * 16),
        "end only: offline frame past 2^31 samples");
  delete offline;

  // The rest of the utterance comes out as online chunks ending with a final one.
  funasr::AudioFrame *frame = nullptr;
  int64_t next_first = 1500 * 16 + 9600;
  bool saw_final = false;
  int chunks = 0;
  int ok_chunks = 0;
  while (s.audio.FetchChunck(frame) == 1) {
    ++chunks;
    ok_chunks += FrameMatches(frame, all, next_first, frame->len) ? 1 : 0;
    next_first += frame->len;
    saw_final = saw_final || frame->is_final;
    delete frame;
    frame = nullptr;
  }
  Check(chunks > 0 && ok_chunks == chunks && saw_final && next_first == 4500 * 16,
        "end only: remaining online chunks past 2^31 samples");
}

void ErasedBufferKeepsPosition() {
  // Outside any speech the buffer is trimmed and offset advances by the amount dropped.
  const int64_t base_ms = kWrapMs - 1000;
  Session s(base_ms);
  s.Feed(MakePcm(16000 * 4));
  s.vad.segments = {};
  s.audio.Split(&s.vad, 9600, false, ASR_TWO_PASS);
  Check(s.audio.offset == base_ms * 16 + 16000 * 2, "offset after trimming exceeds INT32_MAX");
  Check(s.audio.offset > INT32_MAX, "offset is held in 64 bits");
}

void SegmentOutsideBufferIsDropped() {
  const int64_t base_ms = kWrapMs - 1000;
  const int starts_and_ends[2][2] = {
      // starts 0.5 s before the first buffered sample
      {static_cast<int>(base_ms - 500), static_cast<int>(base_ms + 1000)},
      // ends 1 s after the last buffered sample
      {static_cast<int>(base_ms + 1000), static_cast<int>(base_ms + 5000)},
  };
  for (const auto &range : starts_and_ends) {
    Session s(base_ms);
    s.Feed(MakePcm(16000 * 4));
    s.vad.segments = {{range[0], range[1]}};
    s.audio.Split(&s.vad, 9600, false, ASR_TWO_PASS);
    funasr::AudioFrame *online = nullptr;
    funasr::AudioFrame *offline = nullptr;
    Check(s.audio.FetchChunck(online) != 1 && s.audio.FetchTpass(offline) != 1,
          "a segment outside the buffered audio yields no frame");
    delete online;
    delete offline;
  }
}

}  // namespace

int main() {
  SegmentOutsideBufferIsDropped();
  SegmentWithStartAndEnd();
  SegmentStartThenEnd();
  ErasedBufferKeepsPosition();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return EXIT_FAILURE;
  }
  std::printf("audio-split-test: all checks passed\n");
  return EXIT_SUCCESS;
}
