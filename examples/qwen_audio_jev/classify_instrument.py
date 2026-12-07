"""Run the public Jev instrument-choice example through the local FunASR SDK."""

import argparse
import json
import os
from pathlib import Path
import tempfile


def write_decision(output, row):
    payload = json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    stage = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    temporary = Path(stage.name)
    try:
        with stage as out:
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        # Link only the complete file, without replacing a concurrent result.
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-source", type=Path, required=True, help="Official Jev checkout")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Complete local Jev or Tiny export")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; never overwritten")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0",
                        help="One CUDA GPU (default), or native CPU inference for Tiny only")
    args = parser.parse_args()
    examples = args.jev_source.resolve() / "examples"
    fixture = examples / "choice.json"
    if not fixture.is_file() or not (examples / "audios/choice.wav").is_file():
        parser.error("Missing official examples/choice.json or examples/audios/choice.wav")
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint must be a local directory, not a Hub ID")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    output = args.output.parent.resolve() / args.output.name
    if args.checkpoint.resolve() in output.parents:
        parser.error("--output must be outside the checkpoint directory")
    request = json.loads(fixture.read_text(encoding="utf-8"))
    if request["task"] != "choice" or request["audio"] != ["audios/choice.wav"]:
        parser.error("Use the instrument-choice fixture from the documented Jev revision")

    from funasr import AutoModel

    model = AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=str(args.checkpoint.resolve()),
                      device=args.device, disable_update=True, disable_pbar=True)
    rows = model.generate(input=request, key="instrument-demo", jev_base_dir=str(examples))
    row, = rows
    answer = row["decision"]["answers"][request["question_id"]]
    if row["key"] != "instrument-demo" or answer["type"] != "choice" or answer["choice"] not in request["criteria"]:
        raise ValueError("Unexpected instrument-choice response")
    write_decision(output, row)
    print(f"Choice: {answer['choice']}")


if __name__ == "__main__":
    main()
