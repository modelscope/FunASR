"""Optionally give a speaker more time after an unfinished turn."""

import argparse
from functools import partial
from threading import Lock

import numpy as np
from app import SenseVoiceSTT, create_stream
from fastrtc import ReplyOnPause, audio_to_float32


def load_scorer(checkpoint):
    from qwen_audio_jev.turn_completion import load_tiny, score_pcm

    score = load_tiny(checkpoint)
    lock = Lock()

    def complete(audio):
        # Avoid queuing multiple callers behind CPU inference. Busy sessions
        # use FastRTC's normal pause decision.
        if not lock.acquire(blocking=False):
            return True
        try:
            signal = audio_to_float32(audio)
            pcm = np.clip(np.rint(signal * 32768), -32768, 32767).astype("<i2")
            return score_pcm(score, pcm.tobytes()) >= 0.5
        finally:
            lock.release()

    return complete


class WaitForTurn(ReplyOnPause):
    """Keep one unfinished utterance open for up to two more quiet windows."""

    def __init__(self, fn, *, complete, **kwargs):
        super().__init__(fn, **kwargs)
        self.complete = complete
        self.options = kwargs
        self.remaining = 0

    def copy(self):
        # FastRTC copies the handler per connection. Share models, never audio.
        options = dict(self.options, model=self.model, needs_args=self.needs_args)
        return type(self)(self.fn, complete=self.complete, **options)

    def reset(self):
        self.remaining = 0
        super().reset()

    def determine_pause(self, audio, sampling_rate, state):
        paused = super().determine_pause(audio, sampling_rate, state)
        if not paused:
            # FastRTC clears the buffer only after processing a full VAD window.
            if state.buffer is None:
                self.remaining = 0
            return False
        if sampling_rate != 16000 or len(state.stream) >= (
            sampling_rate * self.algo_options.max_continuous_speech_s
        ):
            self.remaining = 0
            return True
        if self.remaining:
            self.remaining -= 1
            return self.remaining == 0
        # Give Jev only the tail. SenseVoice will still get the entire turn.
        if self.complete(state.stream[-8 * sampling_rate :]):
            return True
        self.remaining = 2
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Local Jev-Tiny directory")
    parser.add_argument("--model", default="iic/SenseVoiceSmall")
    args = parser.parse_args()
    handler = partial(WaitForTurn, complete=load_scorer(args.checkpoint))
    create_stream(SenseVoiceSTT(args.model), handler).ui.launch()
