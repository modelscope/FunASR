[简体中文](turn_detection_zh.md) | English

# Has the speaker finished? Turn detection with Jev-Tiny

[Listen to A and B](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=en) and decide when to reply. Both clips have 512 ms of silence added at the end. [Voice activity detection (VAD)](streaming_vad.md) finds a pause. Jev-Tiny uses the preceding speech to estimate whether the speaker has finished.

<details>
<summary>Reveal the two decisions</summary>

<p><strong>A — Keep listening.</strong> Sample 4 scored 0.018 before the pause and 0.186 after it.</p>
<p><strong>B — Reply.</strong> Sample 1 scored 0.997 before the pause and 0.998 after it.</p>
<p>One CPU run scored the clips at the end of each recording. This example replies at 0.5 or above. These two training samples illustrate the decision. Calibrate the threshold on your own conversations and check both interruptions and reply delay.</p>

</details>

Recordings by Pipecat AI and dataset contributors from [Smart Turn v3.2](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source IDs and credits](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/535e912dbd7627b68d62085fe8ebfffcebbd6467/examples/tasks/turn_completion/audio_sources.json). Each excerpt was converted to 16 kHz mono PCM16 and padded with 8,192 silent samples.

## Try a recording

In the [online demo](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion), select **Load A** or **Load B**, then **Check turn**. Choosing your own file or recording audio (0.1–30 seconds) uploads it to Hugging Face.

For private audio, [set up Jev-Tiny on CPU](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu). Run the following in the **Qwen-Audio-Jev** checkout. The script compares five original clips with their padded copies.

```bash
python examples/tasks/turn_completion/compare_pauses.py --checkpoint checkpoints/jev-tiny
```

To try a call, cut the recording at the point where you need a decision. Save that short excerpt as `my-turn.wav` in the checkout. This command evaluates the file as supplied.

```bash
python examples/task_demo.py --task turn_completion --gpus 0 --checkpoint checkpoints/jev-tiny --audio my-turn.wav
```

Read `answers.turn_completion.noul`. A higher score means the speaker is more likely to have finished. [Jev-Tiny weights](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) are for non-commercial use under CC BY-NC-SA 4.0.

## Use the decision in an application

- [LiveKit Agents](agent_integration.md#livekit-agents) uses the score to adjust how long the assistant waits.
- [Pipecat](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples/tasks/turn_completion#pipecat-turn-detection) replays the clips in 20 ms frames through a turn stop strategy.
- [Import the n8n workflow](../examples/openai_api/WORKFLOWS.md#n8n-jev) to see the two branches with public recordings. The workflow sends no replies.

[Model code and more examples on GitHub](https://github.com/QwenAudio/Qwen-Audio-Jev)
