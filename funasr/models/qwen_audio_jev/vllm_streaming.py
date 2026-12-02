"""Per-session acoustic reuse for Jev-Tiny's native vLLM packet API."""
import torch


class _WindowModel:
    """The packet protocol calls this model once per completed acoustic frame."""

    training = False

    def __init__(self, engine, task):
        self.engine = engine
        self.config = engine.frontend.config
        self.task = task

    def parameters(self):
        # JevStreamingSession stages input features beside the CPU embedding table.
        return self.engine.frontend.embedding.parameters()

    def allocate_prompt(self, prefix, marker):
        front = self.engine.frontend
        if len(prefix) + 2 > front.processor.max_length:
            raise ValueError("Streaming context exceeds sequence length")
        self.prompt = torch.empty((front.processor.max_length, self.config.hidden_size),
                                  dtype=front.dtype, device="cpu")
        self.prompt[:len(prefix)] = front.embedding(torch.tensor(prefix, dtype=torch.long))
        self.prompt[len(prefix)+1::2] = front.embedding(torch.tensor(marker, dtype=torch.long))

    def __call__(self, *, input_ids, speech, feature_beg, fake_token_len, decision_position):
        from qwen_audio_jev.hf.modeling_jev import JevModelOutput

        front = self.engine.frontend
        end = decision_position + 1
        with self.engine._lock:
            value, = front.encode_audio(speech[-1:])
            if value.shape != (1, self.config.hidden_size):
                raise ValueError("Each live Jev-Tiny window must produce one acoustic token")
            self.prompt[feature_beg[-1]].copy_(value[0])
            # A retry overwrites the failed window at the same offset. Committed positions
            # are immutable. vLLM evaluates the complete causal text prefix per request.
            prompt = self.prompt[:end]
            output, = self.engine.vllm_engine.encode(
                [{"prompt_embeds": prompt}], pooling_params=self.engine.pooling_params,
                pooling_task="token_embed", use_tqdm=False,
            )
            states = output.outputs.data
            if states.shape != prompt.shape:
                raise ValueError("Unexpected Jev token hidden state shape")
            last = states[-1:].to(front.device, dtype=front.dtype)
            heads = front.decision_heads
            if self.task == "noul":
                return JevModelOutput(noul_logits=heads.noul(last).squeeze(-1))
            if self.task == "score":
                return JevModelOutput(score_logits=heads.score(last))
            return JevModelOutput(choice_logits=heads.choice(last))


def open_session(engine, *, task, question, criteria=None, question_id="q1", score_values=None):
    """Use the SDK packet/session contract with the existing FunASR text engine."""
    from qwen_audio_jev.hf.streaming_jev import JevStreamingSession

    model = _WindowModel(engine, task)
    session = JevStreamingSession(model, engine.frontend.processor, task=task, question=question,
                                  criteria=criteria, question_id=question_id, score_values=score_values)
    model.allocate_prompt(session.prefix, session.marker)
    return session
