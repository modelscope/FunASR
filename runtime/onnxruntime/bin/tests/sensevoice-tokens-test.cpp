#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "sensevoice-tokens.h"

namespace {

struct TestVocab {
  std::vector<std::string> words = {
      "<|zh|>", "<|NEUTRAL|>", "<|Speech|>", "<|withitn|>", "你好",
      "<|woitn|>", "<|en|>", "Hello", "▁world"};
  mutable std::size_t lookups = 0;

  std::string Id2String(int id) const {
    ++lookups;
    return words.at(id);
  }
};

bool Check(const std::vector<int64_t>& ids, const std::string& expected) {
  TestVocab vocab;
  const auto actual = funasr::FormatSenseVoiceTokens(ids, vocab);
  if (actual != expected || vocab.lookups > ids.size()) {
    std::cerr << "Unexpected result for " << ids.size() << " tokens: "
              << actual << " (" << vocab.lookups << " lookups)" << std::endl;
    return false;
  }
  return true;
}

}  // namespace

int main() {
  const std::string zh = "<|zh|><|NEUTRAL|><|Speech|> ";
  const std::string en = "<|en|><|NEUTRAL|><|Speech|> ";
  if (!Check({}, " ") || !Check({0}, " ") || !Check({0, 1}, " ") ||
      !Check({0, 1, 2}, zh) || !Check({0, 1, 2, 5}, zh) ||
      !Check({0, 1, 2, 5, 4}, zh + "你好") ||
      !Check({0, 1, 2, 3, 4}, zh + "你好。") ||
      !Check({6, 1, 2, 3, 7, 8}, en + "Hello world.")) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
