简体中文 | [English](turn_detection.md)

# 说完了吗？用 Jev-Tiny 做话轮检测

[试听 A 和 B](https://qwenaudio.github.io/qwen-audio-jev/turn-completion/?lang=zh)，你会在哪段结束时接话？两段录音末尾都补了 512 毫秒静音。[语音活动检测（VAD）](streaming_vad_zh.md)能找到停顿。Jev-Tiny 根据停顿前的语音，估计说话人是否已经说完。

<details>
<summary>查看两段录音的判断结果</summary>

<p><strong>A 继续听。</strong> 样例 4 补静音前得分为 0.018，补静音后为 0.186。</p>
<p><strong>B 可以接话。</strong> 样例 1 补静音前得分为 0.997，补静音后为 0.998。</p>
<p>以上是一次 CPU 实测结果。示例在录音末尾打分，得分达到 0.5 就接话。两段录音均来自训练集，只用于演示。接入自己的应用时，建议用真实对话校准阈值，同时检查抢话次数和回复延迟。</p>

</details>

录音来自 Pipecat AI 和数据集贡献者的 [Smart Turn v3.2](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可使用。[查看原始编号与署名](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/535e912dbd7627b68d62085fe8ebfffcebbd6467/examples/tasks/turn_completion/audio_sources.json)。每段录音已转成 16 kHz 单声道 PCM16，末尾补了 8,192 个静音采样点。

## 换一段录音试试

打开[在线体验](https://funaudiollm-qwen-audio-jev.hf.space/?demo=turn-completion)，选 **Load A** 或 **Load B**，再点 **Check turn**。选择自己的文件或录音（0.1–30 秒）会把音频上传到 Hugging Face。

处理私密录音时，可以[在本机 CPU 上准备 Jev-Tiny](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/README.zh-CN.md#在-cpu-上试用-tiny)。进入 **Qwen-Audio-Jev** 仓库根目录，运行下面的命令，对比五段原音和补静音后的结果。

```bash
python examples/tasks/turn_completion/compare_pauses.py --checkpoint checkpoints/jev-tiny
```

测试自己的通话时，把录音截到需要判断是否接话的位置，将这段短音频保存为仓库根目录下的 `my-turn.wav`。下面的命令直接使用原音。

```bash
python examples/task_demo.py --task turn_completion --gpus 0 --checkpoint checkpoints/jev-tiny --audio my-turn.wav
```

看输出中的 `answers.turn_completion.noul`，数值越高，说话人越可能已经说完。[Jev-Tiny 权重](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)采用 CC BY-NC-SA 4.0 许可，限非商业用途。

## 接入应用

- [LiveKit Agents](agent_integration_zh.md#livekit-agents) 可根据得分调整语音助手的等待时长。
- [Pipecat](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/main/examples/tasks/turn_completion#pipecat-turn-detection) 按每帧 20 毫秒回放录音，演示何时结束当前话轮。
- [导入 n8n 工作流](../examples/openai_api/WORKFLOWS_zh.md#n8n-jev)，用公开样例分别走一遍接话和等待分支。工作流不会发出回复。

[在 GitHub 查看模型源码和更多示例](https://github.com/QwenAudio/Qwen-Audio-Jev)
