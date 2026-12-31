"""Print speech boundary events in milliseconds from 100 ms chunks."""

from funasr_onnx import Fsmn_vad_online

if __package__:
    from ._vad_demo import load_inputs
else:
    from _vad_demo import load_inputs


def stream(detector, audio):
    state = {"in_cache": []}
    for start in range(0, len(audio), 1600):
        end = min(start + 1600, len(audio))
        state["is_final"] = end == len(audio)
        events = detector(audio_in=audio[start:end], param_dict=state)
        if events and events[0]:
            yield events[0]


def main():
    folder, audio = load_inputs()
    detector = Fsmn_vad_online(folder, quantize=True)
    for events in stream(detector, audio):
        print(events)


if __name__ == "__main__":
    main()
