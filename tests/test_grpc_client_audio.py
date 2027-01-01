from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.parametrize("subtype", ["FLOAT", "DOUBLE", "PCM_16"])
def test_grpc_client_sends_pcm16(tmp_path, monkeypatch, subtype):
    import grpc
    from grpc_tools import protoc

    client_dir = Path(__file__).resolve().parents[1] / "runtime/python/grpc"
    proto = client_dir / "proto"
    monkeypatch.chdir(tmp_path)
    assert (
        protoc.main(
            [
                "protoc",
                f"-I{proto}",
                "--python_out=.",
                "--grpc_python_out=.",
                str(proto / "paraformer.proto"),
            ]
        )
        == 0
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.syspath_prepend(str(client_dir))
    import paraformer_pb2 as pb
    import paraformer_pb2_grpc as rpc
    from grpc_main_client import GrpcClient

    received = bytearray()

    class Receiver(rpc.ASRServicer):
        def Recognize(self, requests, context):
            for request in requests:
                received.extend(request.audio_data)
            yield pb.Response(is_final=True)

    expected = np.array([-32768, -16384, -1, 0, 1, 16384, 32767], dtype="<i2")
    samples = expected if subtype == "PCM_16" else [-1.2, -0.5, -1 / 32768, 0, 1 / 32768, 0.5, 1.0]
    sf.write("input.wav", samples, 16000, subtype=subtype)
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = grpc.server(pool)
        rpc.add_ASRServicer_to_server(Receiver(), server)
        uri = "unix:client.sock"
        server.add_insecure_port(uri)
        server.start()
        try:
            GrpcClient("input.wav", uri, pb.offline)
        finally:
            server.stop(0).wait()

    np.testing.assert_array_equal(np.frombuffer(received, dtype="<i2"), expected)
