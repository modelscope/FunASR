import os
import numpy as np
import sys
import hydra
from omegaconf import DictConfig, OmegaConf, ListConfig
from rapidfuzz.distance import Levenshtein


def compute_wer(
    ref_file,
    hyp_file,
    cer_file,
    cn_postprocess=False,
):
    """Compute wer.
    
        Args:
            ref_file: TODO.
            hyp_file: TODO.
            cer_file: TODO.
            cn_postprocess: TODO.
        """
    rst = {
        "Wrd": 0,
        "Corr": 0,
        "Ins": 0,
        "Del": 0,
        "Sub": 0,
        "Snt": 0,
        "Err": 0.0,
        "S.Err": 0.0,
        "wrong_words": 0,
        "wrong_sentences": 0,
    }

    hyp_dict = {}
    ref_dict = {}
    with open(hyp_file, "r", encoding="utf-8-sig") as hyp_reader:
        for line in hyp_reader:
            fields = line.split()
            if not fields:
                continue
            key, value = fields[0], fields[1:]
            if cn_postprocess:
                value = " ".join(value)
                value = value.replace(" ", "")
                # if value[0] == "请":
                #     value = value[1:]
                value = [x for x in value]
            hyp_dict[key] = value
    with open(ref_file, "r", encoding="utf-8-sig") as ref_reader:
        for line in ref_reader:
            fields = line.split()
            if not fields:
                continue
            key, value = fields[0], fields[1:]
            if cn_postprocess:
                value = " ".join(value)
                value = value.replace(" ", "")
                value = [x for x in value]
            ref_dict[key] = value

    cer_detail_writer = open(cer_file, "w", encoding="utf-8")
    for hyp_key in hyp_dict:
        if hyp_key in ref_dict:
            out_item = compute_wer_by_line(hyp_dict[hyp_key], ref_dict[hyp_key])
            rst["Wrd"] += out_item["nwords"]
            rst["Corr"] += out_item["cor"]
            rst["wrong_words"] += out_item["wrong"]
            rst["Ins"] += out_item["ins"]
            rst["Del"] += out_item["del"]
            rst["Sub"] += out_item["sub"]
            rst["Snt"] += 1
            if out_item["wrong"] > 0:
                rst["wrong_sentences"] += 1
            cer_detail_writer.write(hyp_key + print_cer_detail(out_item) + "\n")
            cer_detail_writer.write(
                "ref:" + "\t" + " ".join(list(map(lambda x: x.lower(), ref_dict[hyp_key]))) + "\n"
            )
            cer_detail_writer.write(
                "hyp:" + "\t" + " ".join(list(map(lambda x: x.lower(), hyp_dict[hyp_key]))) + "\n"
            )
            cer_detail_writer.flush()

    if rst["Wrd"] > 0:
        rst["Err"] = round(rst["wrong_words"] * 100 / rst["Wrd"], 2)
    if rst["Snt"] > 0:
        rst["S.Err"] = round(rst["wrong_sentences"] * 100 / rst["Snt"], 2)

    cer_detail_writer.write("\n")
    cer_detail_writer.write(
        "%WER "
        + str(rst["Err"])
        + " [ "
        + str(rst["wrong_words"])
        + " / "
        + str(rst["Wrd"])
        + ", "
        + str(rst["Ins"])
        + " ins, "
        + str(rst["Del"])
        + " del, "
        + str(rst["Sub"])
        + " sub ]"
        + "\n"
    )
    cer_detail_writer.write(
        "%SER "
        + str(rst["S.Err"])
        + " [ "
        + str(rst["wrong_sentences"])
        + " / "
        + str(rst["Snt"])
        + " ]"
        + "\n"
    )
    cer_detail_writer.write(
        "Scored "
        + str(rst["Snt"])
        + " sentences, "
        + str(len(ref_dict) - rst["Snt"])
        + " not present in hyp."
        + "\n"
    )

    cer_detail_writer.close()


def _alignment_counts(rows, columns, transposed):
    """Carry (distance, insertions, deletions) along the chosen alignment."""
    # A path with distance d needs at least 'gap' vertical steps. Every
    # horizontal step costs two edits (it needs another vertical step).
    # Thus every optimal path stays in -extra <= i - j <= gap + extra.
    distance = Levenshtein.distance(rows, columns)
    gap = len(rows) - len(columns)
    extra = (distance - gap) // 2
    if extra == 0:
        # No horizontal steps are possible, so the edit counts are fixed.
        return distance, gap, 0

    outside = (distance + 1, 0, 0)
    previous_start = 0
    previous = [(j, 0, j) for j in range(min(len(columns), extra) + 1)]
    for i, word in enumerate(rows, 1):
        start = max(0, i - gap - extra)
        stop = min(len(columns), i + extra)
        current = [(i, i, 0)] if start == 0 else []
        previous.append(outside)
        for j in range(max(1, start), stop + 1):
            offset = j - previous_start
            diagonal, above = previous[offset - 1], previous[offset]
            left = current[-1] if current else outside
            if word == columns[j - 1]:
                current.append(diagonal)
            elif diagonal[0] <= above[0] and diagonal[0] <= left[0]:
                current.append((diagonal[0] + 1, diagonal[1], diagonal[2]))
            # Preserve the original tie order: substitution, insertion, deletion.
            # An insertion comes from the left when the axes are swapped.
            elif above[0] < left[0] or (above[0] == left[0] and not transposed):
                current.append((above[0] + 1, above[1] + 1, above[2]))
            else:
                current.append((left[0] + 1, left[1], left[2] + 1))
        previous, previous_start = current, start

    return previous[-1]


def compute_wer_by_line(hyp, ref):
    """Score a hypothesis against a reference, including the edit breakdown."""
    # Use the same token equality for RapidFuzz and the alignment, including
    # distinct tokens such as an empty string and a single NUL character.
    ids = {}
    hyp = [ids.setdefault(word.lower(), len(ids)) for word in hyp]
    ref = [ids.setdefault(word.lower(), len(ids)) for word in ref]

    transposed = len(ref) > len(hyp)
    rows, columns = (ref, hyp) if transposed else (hyp, ref)
    wrong, ins, deletions = _alignment_counts(rows, columns, transposed)
    if transposed:
        ins, deletions = deletions, ins
    substitutions = wrong - ins - deletions
    return {
        "nwords": len(ref),
        "cor": len(ref) - substitutions - deletions,
        "wrong": np.int32(wrong),
        "ins": ins,
        "del": deletions,
        "sub": substitutions,
    }


def print_cer_detail(rst):
    """Print cer detail.
    
        Args:
            rst: TODO.
        """
    # An empty reference (e.g. a silent utterance) has no words; report its
    # errors against one word instead of raising ZeroDivisionError.
    nwords = max(rst["nwords"], 1)
    return (
        "("
        + "nwords="
        + str(rst["nwords"])
        + ",cor="
        + str(rst["cor"])
        + ",ins="
        + str(rst["ins"])
        + ",del="
        + str(rst["del"])
        + ",sub="
        + str(rst["sub"])
        + ") corr:"
        + "{:.2%}".format(rst["cor"] / nwords)
        + ",cer:"
        + "{:.2%}".format(rst["wrong"] / nwords)
    )


@hydra.main(config_name=None, version_base=None)
def main_hydra(cfg: DictConfig):
    """Main hydra.
    
        Args:
            cfg: Configuration overrides.
        """
    ref_file = cfg.get("ref_file", None)
    hyp_file = cfg.get("hyp_file", None)
    cer_file = cfg.get("cer_file", None)
    cn_postprocess = cfg.get("cn_postprocess", False)
    if ref_file is None or hyp_file is None or cer_file is None:
        print(
            "usage : python -m  funasr.metrics.wer ++ref_file=test.ref ++hyp_file=test.hyp ++cer_file=test.wer ++cn_postprocess=false"
        )
        sys.exit(0)

    compute_wer(ref_file, hyp_file, cer_file, cn_postprocess)


if __name__ == "__main__":
    main_hydra()
