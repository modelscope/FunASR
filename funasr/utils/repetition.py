import regex


def detect_and_fix_hallucination(text, max_ngram_length=12, max_occurrences=3):
    """Collapse a repeating suffix without cutting off speech after a repetition."""
    if not text or len(text) < max_ngram_length * 2:
        return text, False

    # Match on the punctuation-free transcript. Most decodes need no
    # truncation, so avoid retaining a source index for every character.
    cleaned = regex.sub(r'\p{P}+', '', text).rstrip()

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

        # Restore offsets only for removed runs before the retained text.
        # A run at the boundary belongs to the quote handling below.
        source_end = match.end(1)
        for run in regex.finditer(r'\p{P}+', text):
            if run.start() >= source_end:
                break
            source_end += run.end() - run.start()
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
