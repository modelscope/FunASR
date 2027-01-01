# Realtime WebSocket Benchmark

Use this benchmark when you need to measure the client-observable behavior of
`examples/industrial_data_pretraining/fun_asr_nano/serve_realtime_ws.py` under
real streaming traffic. Offline `RTFx` and realtime service latency are
different metrics: this page focuses on first update latency, final latency
after `STOP`, response lag, and multi-client behavior.

The benchmark client accepts only 16 kHz mono PCM16 WAV input. Keeping the input
format strict removes resampling and file decoding from the measurement.

## Start the Service

For long continuous speech or multiple browser clients, start with a bounded
partial window and a moderate partial refresh interval:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/industrial_data_pretraining/fun_asr_nano/serve_realtime_ws.py \
    --port 10095 --language 中文 \
    --partial-window-sec 8 --decode-interval 0.8 \
    --vad-device cpu --vad-ncpu 1 \
    --decode-batch-wait-ms 10 --decode-max-batch-size 16 \
    --log-decode-profile
```

Speaker diarization is disabled by default. Add `--enable-spk` only when the
`spk` field is required, and report that setting with the benchmark result.
The `--decode-batch-wait-ms` collection window starts when the first request
enters the queue. If the decoder is still busy when the window expires, the
next batch can still include compatible requests already waiting in the queue.
Set the wait to `0` to batch ready requests without waiting for new arrivals.
Use `--decode-max-batch-size 1` for a single-segment baseline. Keep all batching
flags identical when comparing releases.

## Run a Single Realtime Replay

```bash
python examples/industrial_data_pretraining/fun_asr_nano/realtime_ws_benchmark.py \
    audio_16k_mono_pcm16.wav \
    --server ws://localhost:10095 \
    --clients 1 \
    --output-jsonl realtime_ws_1c.jsonl
```

With pacing enabled, the client sends audio at realtime speed using 100 ms
frames. This is the closest mode to a microphone or browser stream.

## Run Concurrent Replays

```bash
python examples/industrial_data_pretraining/fun_asr_nano/realtime_ws_benchmark.py \
    audio_16k_mono_pcm16.wav \
    --server ws://localhost:10095 \
    --clients 8 \
    --loops 3 \
    --chunk-ms 100 \
    --client-ping-interval 20 \
    --client-ping-timeout 0 \
    --language 中文 \
    --output-jsonl realtime_ws_8c.jsonl
```

Values `<=0` disable the corresponding client ping setting. Record both client
settings when comparing disconnects. The `websockets` library's `max_queue`
setting bounds receive buffering for incoming messages; it doesn't change
ping/pong timeout semantics.

Use a representative audio file. A long, pauseless monologue creates a very
different load shape from turn-taking meetings, because nearly every client is
speaking and triggering partial decodes at the same time.

For an unpaced stress test, add `--no-pace`. Treat that result as a throughput
stress signal, not as user-facing realtime latency.

## Metrics

| Metric | Meaning |
|--------|---------|
| `aggregate_audio_per_wall` | Audio seconds sent by all clients divided by benchmark wall time |
| `first_update_ms_p50/p95` | Time from first audio frame to first result message with `sentences`, `partial`, or `is_final` |
| `first_text_ms_p50/p95` | Time from first audio frame to first result containing non-blank `partial` or sentence `text`, including final-only text |
| `clients_with_text` | Number of clients that received non-blank text; compare with `clients` when interpreting first-text percentiles |
| `final_after_stop_ms_p50/p95` | Time from sending `STOP` to receiving the final result |
| `client_response_lag_ms_p95_max` | Largest per-client p95 of non-final `(client receive time - audio start) - server duration_ms`; useful mainly in paced mode for preview/partial lag |
| `partial_messages` | Count of non-final result messages with a non-empty `partial` |
| `final_messages` | Count of final result messages |
| `clients_missing_final` | Clients that sent all nonempty audio but received no final result |
| `clients_missing_stop` | Clients that sent all nonempty audio but received no STOP acknowledgement |
| `clients_with_errors` | Number of clients with one or more errors |
| `errors` | Total number of error entries across all clients, including repeated errors |

The benchmark exits with status 1 on a server `error` event, a segment
reported in `failed_segments`, or a replay that sent audio without receiving
a final result. Each failed segment contributes one entry to the client's
JSONL `errors` list, even when a preview supplied fallback text. The final
message still counts toward `final_messages`. An empty final without errors
is valid. A missing STOP acknowledgement after a final result remains
visible in `clients_missing_stop`.

If a replay fails, its `audio_seconds` counts only PCM chunks whose WebSocket
send completed. A failed connection contributes zero seconds. This measures
what the client sent. It does not confirm that the server decoded those chunks.

`first_update_ms` is unchanged: an empty result message can set it before any
transcript arrives. Use `first_text_ms` for the first client-visible transcript,
not model token-generation latency or a guarantee that the text is correct or
stable. Each client JSONL row includes both values. A client with no non-blank
text has `first_text_ms: null` and is excluded from the first-text percentiles;
if no client receives text, both percentiles are `null`. Always report
`clients_with_text`, total `clients`, and `errors` together so missing transcripts
cannot look like a latency improvement.

The script can observe only client-side timing and fields returned by the
server. For a performance investigation, add `--log-decode-profile` to record
one structured line per engine call with the request and sample counts, audio
duration range, queue-wait p50/max, and total engine latency. The underlying
Fun-ASR-Nano vLLM path also logs audio-encoder and vLLM-generation time. Collect
those server logs together with GPU memory/utilization and the client JSONL.

When comparing releases, align `partial_messages` as well as audio, clients,
and service flags. A server that blocks its WebSocket event loop can appear to
finish sooner simply because it processes fewer provisional decodes; that is
not an engine-throughput improvement and gives users fewer live updates.

## Concurrency Regression Reference

The following result compares the `v1.4.3` service with the concurrent decode
batching defaults introduced after it. Each service used one H100 80 GB GPU,
vLLM 0.19.1, PyTorch 2.10.0 with CUDA 12.8, server-side FSMN VAD, and speaker
diarization disabled. The candidate used CPU VAD with one thread per session,
the 10 ms decode batch wait, and a maximum decode batch size of 16.

The workload was a 47-second looped Chinese recording sent in paced 100 ms
frames. All clients replayed the same file once and started together.

| Clients | Version | Wall time | Aggregate audio/wall | First update p50/p95 | Final after STOP p50/p95 | Response lag p95 max | Errors |
|---------|---------|-----------|----------------------|----------------------|--------------------------|-----------------------|--------|
| 12 | `v1.4.3` | 66.897 s | 8.431x | 462.0 / 462.1 ms | 19,550.3 / 19,832.9 ms | 17,564.7 ms | 0 |
| 12 | batched candidate | 48.765 s | 11.566x | 484.9 / 488.0 ms | 414.4 / 414.9 ms | 1,047.0 ms | 0 |
| 16 | `v1.4.3` | 87.898 s | 8.555x | 483.4 / 483.5 ms | 40,463.0 / 40,823.3 ms | 36,786.7 ms | 0 |
| 16 | batched candidate | 57.085 s | 13.173x | 515.9 / 525.7 ms | 9,757.6 / 10,051.6 ms | 10,231.4 ms | 0 |

This is a regression reference, not a universal capacity claim. Repeat the
test with production audio and service options before choosing a concurrency
limit. In particular, long speech segments create synchronized, expensive
final decodes that are not representative of every meeting or voice-agent
workload.

## Receive Pressure Acceptance

The bounded receive FIFO and deferred provisional decodes must be evaluated
separately from acoustic throughput. Record both receive limits, actual
`websockets` version, frame size and send interval, and whether the load is paced
or a burst. With `--log-decode-profile`, retain the receive high-water observations
(`peak_messages`, `peak_bytes`, `skipped_partials`) and engine profile together.

Acceptance covers: Ping/Pong during a finite decode stall; explicit close1013
when either receive limit is exceeded; no silent PCM loss/reordering; ordered
START, hotword/language changes, COMMIT and STOP; full completed-segment inputs;
and reader/worker cleanup after disconnect or cancellation. A disconnected or
overloaded session is a failed session, not a completed final. The queue limits
do not bound the whole process: protocol and session buffers remain additional.

Fewer partials mean different work and potentially different context/fallback
observations. Compare first text, preview freshness, complete transcripts and
final latency alongside request counts and encoded seconds; a lower wall time
alone is not a win. Keep low-concurrency interactive cases in the matrix, then
run the reporter's L20 paced47-second/16-client workload and another GPU before
claiming a performance fix. Synthetic blocked-decoder tests establish transport
behavior only; they do not demonstrate GPU capacity or resolve issue#3528.

## Report Template

When publishing a realtime WebSocket benchmark or issue report, include:

| Category | What to record |
|----------|----------------|
| Data | Audio duration, sample rate, language/domain, silence ratio or speaking pattern, and whether the same file was looped |
| Load | `--clients`, `--loops`, `--chunk-ms`, paced or `--no-pace`, client ping interval/timeout, and total benchmark wall time |
| Service | `serve_realtime_ws.py` command, WebSocket ping interval/timeout, `--partial-window-sec`, `--decode-interval`, `--vad-device`, `--vad-ncpu`, `--decode-batch-wait-ms`, `--decode-max-batch-size`, `--log-decode-profile`, `--enable-spk`, language, and hotwords |
| Hardware | GPU/NPU model, GPU count, memory, driver, CUDA/CANN/runtime versions, CPU model, and available RAM |
| Software | `funasr`, PyTorch, torchaudio, vLLM, Python, OS, and container image if any |
| Output | Summary line, JSONL artifact, server logs, and any failed client IDs |

Do not reuse an offline `RTFx` number as a concurrency claim. For realtime
service sizing, benchmark with the actual traffic shape, especially sentence
length, pause distribution, simultaneous speakers, and whether speaker
diarization is enabled.
