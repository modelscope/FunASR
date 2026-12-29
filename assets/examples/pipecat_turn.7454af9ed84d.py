"""Compare an unfinished phrase with the full recording in a local Pipecat pipeline."""

import argparse
import asyncio
import json
import math
import wave


async def replay(pcm, score, model):
    """Run each clip in a new session so no earlier audio enters the decision."""
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import (
        InputAudioRawFrame,
        LLMContextFrame,
        MetricsFrame,
        TranscriptionFrame,
    )
    from pipecat.metrics.metrics import TurnMetricsData
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.services.funasr.stt import FunASRSTTService
    from pipecat.transcriptions.language import Language
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
    from pipecat.turns.user_turn_strategies import UserTurnStrategies
    from pipecat.workers.runner import WorkerRunner
    from qwen_audio_jev.pipecat import JevTurnAnalyzer

    stt = FunASRSTTService(
        device="cpu", settings=FunASRSTTService.Settings(model=model, language=Language.ZH)
    )
    stop = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=JevTurnAnalyzer(score))
    user = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(stop=[stop]),
        ),
    ).user()
    worker = PipelineWorker(
        Pipeline([stt, user]),
        params=PipelineParams(audio_in_sample_rate=16000),
        enable_rtvi=False,
    )
    started, transcribed, scored = asyncio.Event(), asyncio.Event(), asyncio.Event()
    texts, decisions, contexts, stops = [], [], [], []

    @worker.event_handler("on_pipeline_started")
    async def ready(*_):
        started.set()

    @stt.event_handler("on_after_push_frame")
    async def transcript(_, frame):
        if isinstance(frame, TranscriptionFrame):
            texts.append(frame.text)
            transcribed.set()

    @stop.event_handler("on_push_frame")
    async def prediction(_, frame, direction):
        if isinstance(frame, MetricsFrame):
            for metric in frame.data:
                if isinstance(metric, TurnMetricsData):
                    decisions.append(round(metric.probability, 4))
                    scored.set()

    @user.event_handler("on_user_turn_stopped")
    async def stopped(_, strategy, message):
        stops.append(type(strategy).__name__)

    @user.event_handler("on_after_push_frame")
    async def context(_, frame):
        if isinstance(frame, LLMContextFrame):
            messages = frame.context.get_messages()
            if messages:
                contexts.append(messages[-1]["content"])

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), 30)
        # Both clips get one second of silence. Send 20 ms per frame.
        audio = pcm + bytes(32000)
        for offset in range(0, len(audio), 640):
            await worker.queue_frame(InputAudioRawFrame(audio[offset : offset + 640], 16000, 1))
            await asyncio.sleep(0.02)
        try:
            await asyncio.wait_for(asyncio.gather(transcribed.wait(), scored.wait()), 30)
        except TimeoutError as exc:
            raise RuntimeError("Missing transcript or decision. Check speech and VAD logs.") from exc
        await asyncio.sleep(0.5)
        if not await worker.flush_pipeline(timeout=10):
            raise RuntimeError("Pipeline did not drain")
        # Closing the session can flush pending words. Report the state before closing.
        result = {
            "seconds": len(pcm) / 32000,
            "text": texts,
            "completion": decisions,
            "stops": stops,
            "context": contexts,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        await worker.stop_when_done()
        await running


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", help="16 kHz mono PCM16 Mandarin WAV")
    parser.add_argument("--checkpoint", required=True, help="Local Jev-Tiny directory")
    parser.add_argument("--sensevoice", default="iic/SenseVoiceSmall")
    parser.add_argument("--cut", type=float, default=4.0, help="Seconds to keep for the first clip")
    args = parser.parse_args()
    try:
        with wave.open(args.wav) as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                parser.error("Expected 16 kHz mono PCM16 WAV")
            pcm = wav.readframes(wav.getnframes())
    except (OSError, EOFError, wave.Error) as exc:
        parser.error(f"Cannot read WAV file {args.wav!r}: {exc}")
    if not math.isfinite(args.cut) or not 1 <= args.cut * 16000 < len(pcm) // 2:
        parser.error("The cut must be inside the recording")
    split = int(args.cut * 16000) * 2
    from qwen_audio_jev.pipecat import load_tiny

    score = load_tiny(args.checkpoint)
    for clip in (pcm[:split], pcm):
        await replay(clip, score, args.sensevoice)


if __name__ == "__main__":
    asyncio.run(main())
