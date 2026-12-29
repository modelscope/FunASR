import regex


def detect_and_fix_hallucination(text, max_ngram_length=12, max_occurrences=3):
    """Collapse a repeating suffix without cutting off speech after a repetition."""
    if not text or len(text) < max_ngram_length * 2:
        return text, False

    source_positions = []
    cleaned_chars = []
    for index, char in enumerate(text):
        if regex.fullmatch(r'\p{P}', char):
            continue
        cleaned_chars.append(char)
        source_positions.append(index)
    # Only a loop at the end can justify discarding the rest of the decode.
    # Punctuation is already stripped. Ignore trailing spaces for the end check.
    cleaned = ''.join(cleaned_chars).rstrip()

    def truncate_after_first(match):
        def ascii_quote_count(quote, end):
            count = 0
            for index in range(end):
                if text[index] != quote:
                    continue
                if (
                    quote == "'"
                    and index > 0
                    and index + 1 < len(text)
                    and text[index - 1].isalnum()
                    and text[index + 1].isalnum()
                ):
                    continue
                count += 1
            return count

        cleaned_end = match.start(1) + len(match.group(1))
        source_end = source_positions[cleaned_end - 1] + 1
        while source_end < len(text) and regex.fullmatch(
            r'[\p{Pe}\p{Pf}\p{Po}\p{Pd}\p{Pc}]', text[source_end]
        ):
            if (
                text[source_end] in {'"', "'"}
                and ascii_quote_count(text[source_end], source_end) % 2 == 0
            ):
                break
            source_end += 1
        return text[:source_end].rstrip(), True

    # Three spoken words can be intentional emphasis. Require a longer run
    # for space-separated words, and never shorten a sequence of numbers.
    word_repeats = max(4, max_occurrences)
    word_pattern = rf'(?<!\S)(\w+)(?:\s+\1){{{word_repeats - 1},}}\Z'
    match = regex.search(word_pattern, cleaned, regex.IGNORECASE)
    if match:
        if match.group(1).isdecimal():
            return text, False
        return truncate_after_first(match)

    for length in range(1, max_ngram_length):
        pattern = rf'(?<!\d)(?!\d+\Z)(\S{{{length}}})\1{{{max_occurrences - 1},}}\Z'
        match = regex.search(pattern, cleaned)
        if match:
            # III, AAA and short sequences such as 谢谢谢谢 can be legitimate.
            # Apply the short-text guard to the run itself for a single symbol.
            if length == 1 and len(match.group()) < max_ngram_length * 2:
                return text, False
            return truncate_after_first(match)

    return text, False
