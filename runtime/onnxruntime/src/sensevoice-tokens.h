#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace funasr {

// The first three CTC tokens are language, emotion and event. A short
// prediction can end before the optional fourth (text normalization) tag.
template <class Vocabulary>
std::string FormatSenseVoiceTokens(const std::vector<int64_t>& tokens,
                                   const Vocabulary& vocab) {
  if (tokens.size() < 3) {
    return " ";  // Preserve the empty transcript separator.
  }

  const auto language = vocab.Id2String(tokens[0]);
  const auto emotion = vocab.Id2String(tokens[1]);
  const auto event = vocab.Id2String(tokens[2]);
  std::string result = language + emotion + event + " ";
  if (tokens.size() == 3) {
    return result;
  }

  const auto itn = vocab.Id2String(tokens[3]);
  for (std::size_t i = 4; i < tokens.size(); ++i) {
    const auto word = vocab.Id2String(tokens[i]);
    if (word.find("▁") != std::string::npos) {
      result += " " + word.substr(3);
    } else {
      result += word;
    }
  }
  if (itn == "<|withitn|>") {
    result += language == "<|zh|>" ? "。" : ".";
  }
  return result;
}

}  // namespace funasr
