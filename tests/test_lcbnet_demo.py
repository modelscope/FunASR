import subprocess
from pathlib import Path


def test_lcbnet_rerun_replaces_merged_tokens(tmp_path):
    recipe = Path(__file__).resolve().parents[1] / "examples/industrial_data_pretraining/lcbnet"
    demo = (recipe / "demo.sh").read_text(encoding="utf-8")
    merge = demo.split("\nwait\n", 1)[1].split('echo "Computing WER', 1)[0]

    for word in ("first", "updated"):
        parts = [f"utt1 ▁{word}\n", "utt2 ▁second\n"]
        for job, tokens in enumerate(parts, 1):
            path = tmp_path / str(job) / "1best_recog" / "token"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(tokens, encoding="utf-8")

        subprocess.run(["bash", "-ec", "inference_dir=.\nnj=2\n" + merge], cwd=tmp_path, check=True)
        assert (tmp_path / "1best_recog/token").read_text(encoding="utf-8") == "".join(parts)
