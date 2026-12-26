import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


SERVER = Path(__file__).with_name("funasr_mcp.py")


def load_server_module():
    spec = importlib.util.spec_from_file_location("funasr_mcp_test_module", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FunASRMCPTransportTest(unittest.TestCase):
    def test_stdio_uses_newline_delimited_json_rpc(self):
        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "transport-test", "version": "1.0"},
                },
            },
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ]
        stdin = "".join(f"{json.dumps(request)}\n" for request in requests)

        completed = subprocess.run(
            [sys.executable, str(SERVER)],
            input=stdin,
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        responses = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual([response["id"] for response in responses], [1, 2])
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "funasr")
        source_version = (SERVER.parents[2] / "funasr" / "version.txt").read_text().strip()
        self.assertEqual(
            responses[0]["result"]["serverInfo"]["version"], source_version
        )
        self.assertEqual(responses[1]["result"]["tools"][0]["name"], "transcribe_audio")


class FunASRMCPMalformedFrameTest(unittest.TestCase):
    def run_server(self, *lines):
        completed = subprocess.run(
            [sys.executable, str(SERVER)],
            input="".join(f"{line}\n" for line in lines),
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return [json.loads(line) for line in completed.stdout.splitlines()]

    def test_malformed_json_returns_parse_error_and_keeps_serving(self):
        valid = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/list"})
        responses = self.run_server("not-json", valid)
        self.assertEqual(responses[0]["error"]["code"], -32700)
        self.assertIsNone(responses[0]["id"])
        self.assertEqual(responses[1]["id"], 7)

    def test_non_object_frame_returns_invalid_request(self):
        responses = self.run_server("[1, 2]", "42")
        self.assertEqual([r["error"]["code"] for r in responses], [-32600, -32600])

    def test_non_object_params_returns_invalid_params(self):
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": []}
        valid = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        responses = self.run_server(json.dumps(call), json.dumps(valid))
        self.assertEqual(responses[0]["id"], 1)
        self.assertEqual(responses[0]["error"]["code"], -32602)
        self.assertEqual(responses[1]["id"], 2)

    def test_notifications_with_bad_params_get_no_reply(self):
        bad_params = {"jsonrpc": "2.0", "method": "tools/call", "params": []}
        bad_args = {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "transcribe_audio", "arguments": "x"},
        }
        responses = self.run_server(json.dumps(bad_params), json.dumps(bad_args))
        self.assertEqual(responses, [])

    def test_deeply_nested_json_and_invalid_utf8_do_not_kill_server(self):
        valid = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/list"})
        completed = subprocess.run(
            [sys.executable, str(SERVER)],
            input=b"[" * 100000 + b"\n\x80\xff\n" + valid.encode() + b"\n",
            capture_output=True,
            check=False,
            timeout=10,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        responses = [json.loads(line) for line in completed.stdout.decode().splitlines()]
        self.assertEqual([r.get("error", {}).get("code") for r in responses[:2]], [-32700, -32700])
        self.assertEqual(responses[-1]["id"], 5)

    def test_non_object_arguments_returns_invalid_params(self):
        call = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "transcribe_audio", "arguments": "x"},
        }
        responses = self.run_server(json.dumps(call))
        self.assertEqual(responses[0]["error"]["code"], -32602)

    def test_invalid_utf8_inside_json_string_is_rejected_before_dispatch(self):
        invalid = b'{"jsonrpc":"2.0","id":9,"method":"tools/list","params":{"note":"\xff"}}\n'
        valid = b'{"jsonrpc":"2.0","id":10,"method":"tools/list"}\n'
        completed = subprocess.run(
            [sys.executable, str(SERVER)], input=invalid + valid,
            capture_output=True, check=False, timeout=5,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        responses = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0].get("error", {}).get("code"), -32700)
        self.assertIsNone(responses[0]["id"])
        self.assertEqual(responses[1]["id"], 10)
        self.assertIn("tools", responses[1]["result"])

    def test_valid_utf8_replacement_character_is_not_a_parse_error(self):
        request = {"jsonrpc": "2.0", "id": "\ufffd", "method": "tools/list"}
        completed = subprocess.run(
            [sys.executable, str(SERVER)],
            input=(json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"),
            capture_output=True, check=False, timeout=5,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        response = json.loads(completed.stdout)
        self.assertEqual(response["id"], "\ufffd")
        self.assertIn("tools", response["result"])


# Stands in for the funasr package and prints like models, C libraries and child processes do.
NOISY_FUNASR = """
import os
import subprocess
import sys

print("noise: import")


class AutoModel:
    def __init__(self, model, **kwargs):
        print("noise: load")
        if model == "broken":
            raise RuntimeError("cannot load")

    def generate(self, **kwargs):
        print("noise: generate")
        os.write(1, b"noise: file descriptor\\n")
        subprocess.run([sys.executable, "-c", "print('noise: child process')"], check=True)
        return [{"text": "hello"}]
"""


class FunASRMCPStdoutTest(unittest.TestCase):
    def transcribe(self, *command, model="noisy"):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "funasr.py").write_text(NOISY_FUNASR)
            audio = Path(directory, "audio.wav")
            audio.touch()
            call = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "transcribe_audio",
                    "arguments": {"audio_path": str(audio)},
                },
            }
            valid = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
            completed = subprocess.run(
                [sys.executable, *command],
                input=f"{json.dumps(call)}\n{json.dumps(valid)}\n",
                cwd=directory,
                env=dict(os.environ, PYTHONPATH=directory, FUNASR_MODEL=model),
                text=True,
                capture_output=True,
                check=False,
                timeout=30,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("noise", completed.stdout)
        responses = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual([response["id"] for response in responses], [1, 2])
        return responses[0]["result"], completed.stderr

    def test_everything_the_model_prints_goes_to_stderr(self):
        result, stderr = self.transcribe(str(SERVER))
        self.assertEqual(result["content"][0]["text"], "Transcription: hello")
        for source in ("import", "load", "generate", "file descriptor", "child process"):
            self.assertIn(f"noise: {source}", stderr)

    def test_model_that_fails_to_load_leaves_only_the_error_on_stdout(self):
        result, stderr = self.transcribe(str(SERVER), model="broken")
        self.assertTrue(result["isError"])
        self.assertIn("cannot load", result["content"][0]["text"])
        self.assertIn("noise: load", stderr)

    def test_server_started_without_stderr_still_answers(self):
        launcher = (
            "import os, runpy, sys; os.close(2); sys.stderr = None; "
            "runpy.run_path(sys.argv[1], run_name='__main__')"
        )
        result, _ = self.transcribe("-c", launcher, str(SERVER))
        self.assertEqual(result["content"][0]["text"], "Transcription: hello")


class FunASRMCPConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.server = load_server_module()

    def test_get_model_honors_model_and_device_environment(self):
        model = object()
        auto_model = Mock(return_value=model)
        fake_funasr = types.SimpleNamespace(AutoModel=auto_model)

        with patch.dict(sys.modules, {"funasr": fake_funasr}), patch.dict(
            os.environ,
            {"FUNASR_MODEL": "custom/model", "FUNASR_DEVICE": "cuda:1"},
        ):
            self.assertIs(self.server.get_model(), model)

        auto_model.assert_called_once_with(
            model="custom/model",
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device="cuda:1",
            disable_update=True,
        )

    def test_initialize_reports_installed_funasr_version(self):
        with tempfile.TemporaryDirectory() as package_dir:
            (Path(package_dir) / "version.txt").write_text("9.9.9")
            package_spec = types.SimpleNamespace(
                submodule_search_locations=[package_dir]
            )
            with patch.object(
                self.server, "find_spec", return_value=package_spec
            ), patch.object(self.server, "send_response") as send_response:
                self.server.handle_request({"id": 1, "method": "initialize"})

        server_info = send_response.call_args[0][1]["serverInfo"]
        self.assertEqual(server_info["version"], "9.9.9")

    def test_transcribe_forwards_language_to_model(self):
        model = Mock()
        model.generate.return_value = [{"text": "<|yue|><|Speech|> nei hou"}]

        with patch.object(self.server, "get_model", return_value=model):
            result = self.server.transcribe("audio.wav", language="yue")

        model.generate.assert_called_once_with(
            input="audio.wav", batch_size=1, language="yue"
        )
        self.assertEqual(result, {"text": "nei hou"})


class FunASRMCPToolContractTest(unittest.TestCase):
    def setUp(self):
        self.server = load_server_module()

    def test_tool_contract_matches_default_sensevoice_capabilities(self):
        with patch.object(self.server, "send_response") as send_response:
            self.server.handle_request({"id": 1, "method": "tools/list"})

        tool = send_response.call_args[0][1]["tools"][0]
        description = tool["description"]
        language_schema = tool["inputSchema"]["properties"]["language"]

        self.assertIn("Mandarin", description)
        self.assertIn("Cantonese", description)
        self.assertNotIn("50+", description)
        self.assertNotIn("diarization", description.lower())
        self.assertNotIn("timestamp", description.lower())
        self.assertEqual(
            language_schema["enum"], ["auto", "zh", "yue", "en", "ja", "ko"]
        )

    def test_tool_contract_explains_usage_side_effects_and_path_scope(self):
        with patch.object(self.server, "send_response") as send_response:
            self.server.handle_request({"id": 1, "method": "tools/list"})

        tool = send_response.call_args[0][1]["tools"][0]
        description = tool["description"].lower()
        properties = tool["inputSchema"]["properties"]
        audio_path_description = properties["audio_path"]["description"].lower()
        language_description = properties["language"]["description"].lower()

        self.assertIn("use this tool", description)
        self.assertIn("do not use", description)
        self.assertIn("first call", description)
        self.assertIn("model cache", description)
        self.assertIn("segments", description)
        self.assertIn("local", audio_path_description)
        self.assertIn("container", audio_path_description)
        self.assertIn("url", audio_path_description)
        self.assertIn("auto", language_description)
        self.assertIn("explicit", language_description)

    def test_empty_audio_path_returns_a_parameter_error(self):
        with patch.object(self.server, "send_response") as send_response:
            self.server.handle_request(
                {
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "transcribe_audio",
                        "arguments": {"audio_path": ""},
                    },
                }
            )

        result = send_response.call_args[0][1]
        self.assertTrue(result["isError"])
        self.assertIn("audio_path is required", result["content"][0]["text"])

    def test_unsupported_language_is_rejected_before_inference(self):
        with tempfile.NamedTemporaryFile() as audio_file, patch.object(
            self.server, "transcribe"
        ) as transcribe, patch.object(
            self.server, "send_response"
        ) as send_response:
            self.server.handle_request(
                {
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "transcribe_audio",
                        "arguments": {
                            "audio_path": audio_file.name,
                            "language": "fr",
                        },
                    },
                }
            )

        transcribe.assert_not_called()
        result = send_response.call_args[0][1]
        self.assertTrue(result["isError"])
        self.assertIn("unsupported language", result["content"][0]["text"])

    def test_user_home_is_expanded_before_file_validation(self):
        with patch.object(
            self.server.os.path,
            "expanduser",
            return_value="/home/user/audio.wav",
        ) as expanduser, patch.object(
            self.server.os.path, "isfile", return_value=True
        ), patch.object(
            self.server, "transcribe", return_value={"text": "hello"}
        ) as transcribe, patch.object(
            self.server, "send_response"
        ):
            self.server.handle_request(
                {
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "transcribe_audio",
                        "arguments": {"audio_path": "~/audio.wav"},
                    },
                }
            )

        expanduser.assert_called_once_with("~/audio.wav")
        transcribe.assert_called_once_with("/home/user/audio.wav", "auto")

    def test_inference_error_is_returned_without_crashing_server(self):
        with tempfile.NamedTemporaryFile() as audio_file, patch.object(
            self.server, "transcribe", side_effect=RuntimeError("model unavailable")
        ), patch.object(self.server, "send_response") as send_response:
            self.server.handle_request(
                {
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "transcribe_audio",
                        "arguments": {"audio_path": audio_file.name},
                    },
                }
            )

        result = send_response.call_args[0][1]
        self.assertTrue(result["isError"])
        self.assertIn("model unavailable", result["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
