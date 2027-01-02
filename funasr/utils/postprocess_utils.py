# Copyright (c) Alibaba, Inc. and its affiliates.

import string
import logging
import unicodedata
from typing import Any, List, Union


def isChinese(ch: str):
    """Ischinese.
    
        Args:
            ch: TODO.
        """
    if "\u4e00" <= ch <= "\u9fff" or "\u0030" <= ch <= "\u0039" or ch == "@":
        return True
    return False


def isAllChinese(word: Union[List[Any], str]):
    """Isallchinese.
    
        Args:
            word: TODO.
        """
    word_lists = []
    for i in word:
        cur = i.replace(" ", "")
        cur = cur.replace("</s>", "")
        cur = cur.replace("<s>", "")
        cur = cur.replace("<unk>", "")
        cur = cur.replace("<OOV>", "")
        word_lists.append(cur)

    if len(word_lists) == 0:
        return False

    for ch in word_lists:
        if not ch or "@@" in ch:
            return False
        for char in ch:
            if not isChinese(char):
                return False
    return True


def isAllAlpha(word: Union[List[Any], str]):
    """Isallalpha.
    
        Args:
            word: TODO.
        """
    word_lists = []
    for i in word:
        cur = i.replace(" ", "")
        cur = cur.replace("</s>", "")
        cur = cur.replace("<s>", "")
        cur = cur.replace("<unk>", "")
        cur = cur.replace("<OOV>", "")
        word_lists.append(cur)

    if len(word_lists) == 0:
        return False

    for ch in word_lists:
        if not ch:
            return False
        for char in ch:
            if char != "'" and (not char.isalpha() or isChinese(char)):
                return False

    return True


# def abbr_dispose(words: List[Any]) -> List[Any]:
def abbr_dispose(words: List[Any], time_stamp: List[List] = None) -> List[Any]:
    """Abbr dispose.
    
        Args:
            words: TODO.
            time_stamp: TODO.
        """
    words_size = len(words)
    word_lists = []
    abbr_begin = []
    abbr_end = []
    last_num = -1
    ts_lists = []
    ts_nums = []
    ts_index = 0
    for num in range(words_size):
        if num <= last_num:
            continue

        if len(words[num]) == 1 and words[num].encode("utf-8").isalpha():
            if (
                num + 1 < words_size
                and words[num + 1] == " "
                and num + 2 < words_size
                and len(words[num + 2]) == 1
                and words[num + 2].encode("utf-8").isalpha()
            ):
                # found the begin of abbr
                abbr_begin.append(num)
                num += 2
                abbr_end.append(num)
                # to find the end of abbr
                while True:
                    num += 1
                    if num < words_size and words[num] == " ":
                        num += 1
                        if (
                            num < words_size
                            and len(words[num]) == 1
                            and words[num].encode("utf-8").isalpha()
                        ):
                            abbr_end.pop()
                            abbr_end.append(num)
                            last_num = num
                        else:
                            break
                    else:
                        break

    for num in range(words_size):
        if words[num] == " ":
            ts_nums.append(ts_index)
        else:
            ts_nums.append(ts_index)
            ts_index += 1
    last_num = -1
    for num in range(words_size):
        if num <= last_num:
            continue

        if num in abbr_begin:
            if time_stamp is not None:
                begin = time_stamp[ts_nums[num]][0]
            abbr_word = words[num].upper()
            num += 1
            while num < words_size:
                if num in abbr_end:
                    abbr_word += words[num].upper()
                    last_num = num
                    break
                else:
                    if words[num].encode("utf-8").isalpha():
                        abbr_word += words[num].upper()
                num += 1
            word_lists.append(abbr_word)
            if time_stamp is not None and ts_nums[num] < len(time_stamp):
                end = time_stamp[ts_nums[num]][1]
                ts_lists.append([begin, end])
        else:
            word_lists.append(words[num])
            # length of time_stamp may not equal to length of words because of the (somehow improper) threshold set in timestamp_tools.py line 46, e.g., length of time_stamp can be zero but length of words is not.
            # Moreover, move "word_lists.append(words[num])" into if clause, to keep length of word_lists and length of ts_lists equal.
            if time_stamp is not None and ts_nums[num] < len(time_stamp) and words[num] != " ":
                begin = time_stamp[ts_nums[num]][0]
                end = time_stamp[ts_nums[num]][1]
                ts_lists.append([begin, end])
                begin = end

    if time_stamp is not None:
        return word_lists, ts_lists
    else:
        return word_lists


def sentence_postprocess(words: List[Any], time_stamp: List[List] = None):
    """Sentence postprocess.
    
        Args:
            words: TODO.
            time_stamp: TODO.
        """
    middle_lists = []
    word_lists = []
    word_item = ""
    ts_lists = []
    kept_indices = []

    # wash words lists
    for index, i in enumerate(words):
        word = ""
        if isinstance(i, str):
            word = i
        else:
            word = i.decode("utf-8")

        if word in ["<s>", "</s>", "<unk>", "<OOV>"]:
            continue
        else:
            middle_lists.append(word)
            kept_indices.append(index)

    # Timestamps use original token indices. Only trailing filtered tokens
    # may be missing timestamps; guessing alignment would silently shift words.
    if time_stamp is not None:
        if max(kept_indices, default=-1) >= len(time_stamp):
            raise ValueError("time_stamp is missing a retained token timestamp")
        time_stamp = [time_stamp[index] for index in kept_indices]

    # all chinese characters
    if isAllChinese(middle_lists):
        for i, ch in enumerate(middle_lists):
            word_lists.append(ch.replace(" ", ""))
        if time_stamp is not None:
            ts_lists = time_stamp

    # all alpha characters
    elif isAllAlpha(middle_lists):
        ts_flag = True
        for i, ch in enumerate(middle_lists):
            if ts_flag and time_stamp is not None:
                begin = time_stamp[i][0]
                end = time_stamp[i][1]
            word = ""
            if "@@" in ch:
                word = ch.replace("@@", "")
                word_item += word
                if time_stamp is not None:
                    ts_flag = False
                    end = time_stamp[i][1]
            else:
                word_item += ch
                word_lists.append(word_item)
                word_lists.append(" ")
                word_item = ""
                if time_stamp is not None:
                    ts_flag = True
                    end = time_stamp[i][1]
                    ts_lists.append([begin, end])
                    begin = end

    # mix characters
    else:
        alpha_blank = False
        ts_flag = True
        begin = -1
        end = -1
        for i, ch in enumerate(middle_lists):
            # an open "@@" word ends before a token that cannot continue it
            if word_item and "@@" not in ch and not isAllAlpha(ch):
                word_lists.append(word_item)
                word_item = ""
                if time_stamp is not None:
                    ts_flag = True
                    ts_lists.append([begin, end])
            if ts_flag and time_stamp is not None:
                begin = time_stamp[i][0]
                end = time_stamp[i][1]
            word = ""
            if isAllChinese([ch]):
                if alpha_blank is True:
                    word_lists.pop()
                word_lists.append(ch)
                alpha_blank = False
                if time_stamp is not None:
                    ts_flag = True
                    ts_lists.append([begin, end])
                    begin = end
            elif "@@" in ch:
                word = ch.replace("@@", "")
                word_item += word
                alpha_blank = False
                if time_stamp is not None:
                    ts_flag = False
                    end = time_stamp[i][1]
            elif isAllAlpha(ch):
                word_item += ch
                word_lists.append(word_item)
                word_lists.append(" ")
                word_item = ""
                alpha_blank = True
                if time_stamp is not None:
                    ts_flag = True
                    end = time_stamp[i][1]
                    ts_lists.append([begin, end])
                    begin = end
            else:
                # A mixed token keeps one timestamp. Only its outer letters
                # determine the spaces in "hello world中" and "中hello world".
                mixed_letters = ch.isalpha()
                if alpha_blank and (not mixed_letters or isChinese(ch[0])):
                    word_lists.pop()
                word_lists.append(ch)
                alpha_blank = mixed_letters and not isChinese(ch[-1])
                if alpha_blank:
                    word_lists.append(" ")
                # abbr_dispose consumes timestamps only for non-space words.
                if time_stamp is not None and ch != " ":
                    ts_lists.append([time_stamp[i][0], time_stamp[i][1]])

    if time_stamp is not None:
        word_lists, ts_lists = abbr_dispose(word_lists, ts_lists)
    else:
        word_lists = abbr_dispose(word_lists)

    # a trailing "@@" piece (e.g. a streaming chunk ending inside a word) is still a word,
    # but not a spelled letter: "i", "w@@" is the start of "i wonder", not "IW"
    if word_item:
        word_lists.append(word_item)
        if time_stamp is not None:
            ts_lists.append([begin, end])

    if time_stamp is not None:
        real_word_lists = []
        for ch in word_lists:
            if ch != " ":
                real_word_lists.append(ch)
        sentence = " ".join(real_word_lists).strip()
        return sentence, ts_lists, real_word_lists
    else:
        real_word_lists = []
        for ch in word_lists:
            if ch != " ":
                real_word_lists.append(ch)
        sentence = "".join(word_lists).strip()
        return sentence, real_word_lists


def sentence_postprocess_chunk(words: List[Any], cache: dict):
    """Postprocess the tokens of one streaming chunk.

    Callers join the texts of the chunks. The chunk is therefore read together with the
    word before it, so that a new English word brings the space in front of it and the
    rest of a split word does not.

    Args:
        words: tokens of this chunk.
        cache: state of the stream, keeps the last word for the next chunk.
    """
    previous = cache.get("last_tokens", [])
    previous_text = sentence_postprocess(previous)[0]
    tokens = previous + [word for word in words if word not in ("<s>", "</s>", "<unk>", "<OOV>")]
    text = sentence_postprocess(tokens)[0][len(previous_text) :]
    # Keep the pieces of the last word only, it decides about the next space.
    start = max(len(tokens) - 1, 0)
    while start > 0 and tokens[start - 1].endswith("@@"):
        start -= 1
    cache["last_tokens"] = tokens[start:]
    return text, sentence_postprocess(words)[1]


def sentence_postprocess_sentencepiece(words):
    """Sentence postprocess sentencepiece.
    
        Args:
            words: TODO.
        """
    middle_lists = []
    word_lists = []
    word_item = ""

    # wash words lists
    for i in words:
        word = ""
        if isinstance(i, str):
            word = i
        else:
            word = i.decode("utf-8")

        if word in ["<s>", "</s>", "<unk>", "<OOV>"]:
            continue
        else:
            middle_lists.append(word)

    # all alpha characters
    for i, ch in enumerate(middle_lists):
        word = ""
        if "\u2581" in ch and i == 0:
            word_item = ""
            word = ch.replace("\u2581", "")
            word_item += word
        elif "\u2581" in ch and i != 0:
            word_lists.append(word_item)
            word_lists.append(" ")
            word_item = ""
            word = ch.replace("\u2581", "")
            word_item += word
        else:
            word_item += ch
    if word_item is not None:
        word_lists.append(word_item)
    # word_lists = abbr_dispose(word_lists)
    real_word_lists = []
    for index, ch in enumerate(word_lists):
        if ch != " ":
            if ch == "i":
                ch = ch.replace("i", "I")
            elif ch == "i'm":
                ch = ch.replace("i'm", "I'm")
            elif ch == "i've":
                ch = ch.replace("i've", "I've")
            elif ch == "i'll":
                ch = ch.replace("i'll", "I'll")
            word_lists[index] = ch
            real_word_lists.append(ch)
    sentence = "".join(word_lists)
    return sentence, real_word_lists


def sentencepiece_word_timestamps(
    tokens: Union[str, List[str]], time_stamp: List[List]
) -> List[List]:
    """Merge per-piece timestamps into one [start, end] per word.

    A piece starting with the SentencePiece marker "\u2581" begins a new word, the same
    way DecodePieces joins pieces into text, so the result lines up with text.split().
    """
    word_time_stamp = []
    new_word = True
    for token, (start, end) in zip(tokens, time_stamp):
        if token == "<unk>":
            # DecodePieces writes <unk> as " ⁇ ", a word of its own
            word_time_stamp.append([start, end])
            new_word = True
            continue
        # a space shows up when the tokenizer has no token list and ids2tokens returns decoded text
        if token[:1] in ("\u2581", " "):
            new_word = True
            token = token[1:]
        if not token:
            # a bare marker only says that the next piece starts a word
            continue
        if new_word or not word_time_stamp:
            word_time_stamp.append([start, end])
        else:
            word_time_stamp[-1][1] = end
        new_word = False
    return word_time_stamp


emo_dict = {
    "<|HAPPY|>": "😊",
    "<|SAD|>": "😔",
    "<|ANGRY|>": "😡",
    "<|NEUTRAL|>": "",
    "<|FEARFUL|>": "😰",
    "<|DISGUSTED|>": "🤢",
    "<|SURPRISED|>": "😮",
}

event_dict = {
    "<|BGM|>": "🎼",
    "<|Speech|>": "",
    "<|Applause|>": "👏",
    "<|Laughter|>": "😀",
    "<|Cry|>": "😭",
    "<|Sneeze|>": "🤧",
    "<|Breath|>": "",
    "<|Cough|>": "😷",
}

lang_dict = {
    "<|zh|>": "<|lang|>",
    "<|en|>": "<|lang|>",
    "<|yue|>": "<|lang|>",
    "<|ja|>": "<|lang|>",
    "<|ko|>": "<|lang|>",
    "<|nospeech|>": "<|lang|>",
}

emoji_dict = {
    "<|nospeech|><|Event_UNK|>": "❓",
    "<|zh|>": "",
    "<|en|>": "",
    "<|yue|>": "",
    "<|ja|>": "",
    "<|ko|>": "",
    "<|nospeech|>": "",
    "<|HAPPY|>": "😊",
    "<|SAD|>": "😔",
    "<|ANGRY|>": "😡",
    "<|NEUTRAL|>": "",
    "<|BGM|>": "🎼",
    "<|Speech|>": "",
    "<|Applause|>": "👏",
    "<|Laughter|>": "😀",
    "<|FEARFUL|>": "😰",
    "<|DISGUSTED|>": "🤢",
    "<|SURPRISED|>": "😮",
    "<|Cry|>": "😭",
    "<|EMO_UNKNOWN|>": "",
    "<|Sneeze|>": "🤧",
    "<|Breath|>": "",
    "<|Cough|>": "😷",
    "<|Sing|>": "",
    "<|Speech_Noise|>": "",
    "<|withitn|>": "",
    "<|woitn|>": "",
    "<|GBG|>": "",
    "<|Event_UNK|>": "",
}

emo_set = {"😊", "😔", "😡", "😰", "🤢", "😮"}
event_set = {
    "🎼",
    "👏",
    "😀",
    "😭",
    "🤧",
    "😷",
}


def format_str_v2(s):
    """Format str v2.
    
        Args:
            s: TODO.
        """
    sptk_dict = {}
    for sptk in emoji_dict:
        sptk_dict[sptk] = s.count(sptk)
        s = s.replace(sptk, "")
    emo = "<|NEUTRAL|>"
    for e in emo_dict:
        if sptk_dict[e] > sptk_dict[emo]:
            emo = e
    for e in event_dict:
        if sptk_dict[e] > 0:
            s = event_dict[e] + s
    s = s + emo_dict[emo]

    for emoji in emo_set.union(event_set):
        s = s.replace(" " + emoji, emoji)
        s = s.replace(emoji + " ", emoji)
    return s.strip()


def remove_symbols(text):
    """Drop punctuation and symbols but keep the vowel signs and tone marks of a word.

    Scripts such as Devanagari and Thai write them as combining marks, which ``\\w``
    does not match. Variation selectors are marks too, but only pick a glyph.
    """
    return "".join(
        ch
        for ch in text
        if ch.isalnum()
        or ch == "_"
        or ch.isspace()
        or (
            unicodedata.category(ch) in ("Mn", "Mc")
            and "VARIATION SELECTOR" not in unicodedata.name(ch)
        )
    )


def _is_spaced_char(ch):
    """Latin and Hangul text separates words with spaces; CJK text does not."""
    return (ch.isascii() and not ch.isspace()) or "\uac00" <= ch <= "\ud7a3"


def _is_unspaced_char(char):
    """Recognize scripts that normally omit spaces, including halfwidth kana."""
    if "\uff61" <= char <= "\uff9f" or "\u0e00" <= char <= "\u0e7f":  # Japanese, Thai
        return True
    return (
        unicodedata.east_asian_width(char) in "WF"
        and not unicodedata.name(char, "").startswith("HANGUL")
    )


def rich_transcription_postprocess(s):
    """Rich transcription postprocess.
    
        Args:
            s: TODO.
        """
    def get_emo(s):
        """Get emo.
        
            Args:
                s: TODO.
            """
        return s[-1] if s[-1] in emo_set else None

    def get_event(s):
        """Get event.
        
            Args:
                s: TODO.
            """
        return s[0] if s[0] in event_set else None

    s = s.replace("<|nospeech|><|Event_UNK|>", "❓")
    for lang in lang_dict:
        s = s.replace(lang, "<|lang|>")
    s_list = [format_str_v2(s_i).strip(" ") for s_i in s.split("<|lang|>")]
    new_s = " " + s_list[0]
    cur_ent_event = get_event(new_s)
    for i in range(1, len(s_list)):
        if len(s_list[i]) == 0:
            continue
        event = get_event(s_list[i])
        if event == cur_ent_event and event != None:
            s_list[i] = s_list[i][1:]
        if len(s_list[i]) == 0:
            continue
        # else:
        cur_ent_event = event
        if get_emo(s_list[i]) != None and get_emo(s_list[i]) == get_emo(new_s):
            new_s = new_s[:-1]
        segment = s_list[i].strip()
        # Each VAD segment is its own <|lang|> block; keep the word boundary between them.
        if segment and _is_spaced_char(new_s[-1]) and _is_spaced_char(segment[0]):
            new_s += " "
        new_s += segment
    new_s = new_s.replace("The.", " ")
    return new_s.strip()
