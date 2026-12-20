from funasr.utils.misc import load_scp_as_dict, load_scp_as_list


def test_load_scp_helpers_skip_blank_lines(tmp_path):
    scp = tmp_path / "wav.scp"
    scp.write_text("utt1 /a.wav\n\nutt2 /b.wav\n   \n", encoding="utf-8")

    assert load_scp_as_dict(str(scp)) == {"utt1": "/a.wav", "utt2": "/b.wav"}
    assert load_scp_as_list(str(scp)) == [("utt1", "/a.wav"), ("utt2", "/b.wav")]
