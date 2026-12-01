"""Run the public Jev instrument-choice example through the local FunASR SDK."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-source", type=Path, required=True, help="Official Jev checkout")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Complete local Jev or Tiny export")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; never overwritten")
    args = parser.parse_args()
    examples = args.jev_source.resolve() / "examples"
    fixture = examples / "choice.json"
    if not fixture.is_file() or not (examples / "audios/choice.wav").is_file():
        parser.error("Missing official examples/choice.json or examples/audios/choice.wav")
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint must be a local directory, not a Hub ID")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    request = json.loads(fixture.read_text(encoding="utf-8"))
    if request["task"] != "choice" or request["audio"] != ["audios/choice.wav"]:
        parser.error("Use the instrument-choice fixture from the documented Jev revision")

    from funasr import AutoModel

    model = AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=str(args.checkpoint.resolve()),
                      device="cuda:0", disable_update=True, disable_pbar=True)
    rows = model.generate(input=request, key="instrument-demo", jev_base_dir=str(examples))
    row, = rows
    answer = row["decision"]["answers"][request["question_id"]]
    if row["key"] != "instrument-demo" or answer["type"] != "choice" or answer["choice"] not in request["criteria"]:
        raise ValueError("Unexpected instrument-choice response")
    payload = json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")
    print(f"Choice: {answer['choice']}")


if __name__ == "__main__":
    main()
