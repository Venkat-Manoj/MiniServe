from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from pathlib import Path
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: tuple[int, ...]


class Engine(Protocol):
    model_id: str
    device: str

    def generate_batch(self, prompts: list[str], max_new_tokens: int) -> list[Generation]: ...
    def stream_one(self, prompt: str, max_new_tokens: int) -> Iterator[str]: ...
    def status(self) -> dict[str, object]: ...


class FakeEngine:
    """Deterministic test backend. It never loads Torch or probes a GPU."""
    model_id = "fake"
    device = "test"

    def generate_batch(self, prompts: list[str], max_new_tokens: int) -> list[Generation]:
        return [Generation(f"TEST MODE response {i + 1}", tuple(range(1, min(5, max_new_tokens) + 1))) for i, _ in enumerate(prompts)]

    def status(self) -> dict[str, object]:
        return {"ready": True, "model": self.model_id, "device": self.device, "test_mode": True}

    def stream_one(self, prompt: str, max_new_tokens: int) -> Iterator[str]:
        yield "TEST MODE "
        yield "stream response"


class TransformersEngine:
    def __init__(self, model_id: str, revision: str, device: str, dtype: str, cache_dir: str, offline: bool = False) -> None:
        local_cache = Path(cache_dir).expanduser().resolve()
        local_cache.mkdir(parents=True, exist_ok=True)
        # Keep model cache local to this project and prevent implicit use of a
        # Hugging Face token stored in the user's profile.
        os.environ["HF_HOME"] = str(local_cache / "hf-home")
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this Python environment")
        if dtype == "auto":
            dtype = "float16" if device == "cuda" else "float32"
        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        if dtype == "bfloat16" and device == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support the requested bfloat16 inference dtype")
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=str(local_cache), trust_remote_code=False,
                                                       local_files_only=offline)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, cache_dir=str(local_cache), trust_remote_code=False, local_files_only=offline,
            dtype=dtype_map[dtype], low_cpu_mem_usage=True,
        ).to(device)
        self.model.eval()
        if self.model.generation_config is not None:
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None
        self._lock = threading.Lock()
        config = self.model.config
        layers = int(getattr(config, "num_hidden_layers", getattr(config, "n_layer", 0)))
        heads = int(getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", getattr(config, "n_head", 0))))
        hidden = int(getattr(config, "hidden_size", getattr(config, "n_embd", 0)))
        attention_heads = max(1, int(getattr(config, "num_attention_heads", getattr(config, "n_head", 1))))
        self.kv_bytes_per_token = 2 * layers * heads * (hidden // attention_heads) * torch.tensor([], dtype=dtype_map[dtype]).element_size()

    def generate_batch(self, prompts: list[str], max_new_tokens: int) -> list[Generation]:
        torch = self.torch
        with self._lock, torch.inference_mode():
            formatted = [self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            ) if getattr(self.tokenizer, "chat_template", None) else prompt for prompt in prompts]
            batch = self.tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=2048)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            if self.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            output = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True, return_dict_in_generate=True,
            )
            suffixes = output.sequences[:, input_ids.shape[1]:]
            rows: list[Generation] = []
            for row in suffixes:
                ids = tuple(int(token) for token in row.tolist())
                rows.append(Generation(self.tokenizer.decode(ids, skip_special_tokens=True), ids))
            return rows

    def stream_one(self, prompt: str, max_new_tokens: int) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False) if self.tokenizer.chat_template else prompt
        batch = self.tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048)
        batch = {name: value.to(self.device) for name, value in batch.items()}
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120)
        errors: list[BaseException] = []

        def generate() -> None:
            try:
                with self._lock, self.torch.inference_mode():
                    self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id, use_cache=True, streamer=streamer)
            except BaseException as exc:
                errors.append(exc)
                streamer.on_finalized_text("", stream_end=True)

        worker = threading.Thread(target=generate, name="miniserve-stream-generation", daemon=False)
        worker.start()
        try:
            for fragment in streamer:
                if fragment:
                    yield fragment
        finally:
            worker.join()
        if errors:
            raise RuntimeError(f"Streaming generation failed ({type(errors[0]).__name__}).") from None

    def status(self) -> dict[str, object]:
        torch = self.torch
        result: dict[str, object] = {"ready": True, "model": self.model_id, "revision": self.revision,
            "device": self.device, "dtype": self.dtype, "test_mode": False}
        if self.device == "cuda":
            result.update({"gpu_name": torch.cuda.get_device_name(), "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated()),
                           "gpu_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                           "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved()),
                           "kv_cache_estimate_bytes_per_token": int(self.kv_bytes_per_token)})
        return result
