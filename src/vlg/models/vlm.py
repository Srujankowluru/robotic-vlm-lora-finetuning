"""VLM loading (Qwen3-VL NF4 QLoRA, SmolVLM bf16 LoRA), QA datasets, collators and generation.

The base model is always frozen; only LoRA adapters train. The pretrained model is recovered
with `peft_model.disable_adapter()`, so baseline and fine-tuned outputs come from one copy of
the weights.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

IGNORE_INDEX = -100


# --------------------------------------------------------------------------- loading

def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available. V2 does not fall back to CPU for model runs.")


def load_model(mcfg: dict):
    """Return (processor, model) on cuda:0 per `model:` config."""
    from transformers import AutoProcessor, BitsAndBytesConfig

    require_cuda()
    name = mcfg["name"]
    family = mcfg["family"]
    if family == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(name, min_pixels=mcfg["min_pixels"], max_pixels=mcfg["max_pixels"])
        quant = None
        if mcfg.get("load_in_4bit", True):
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            name, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    elif family == "smolvlm":
        from transformers import AutoModelForImageTextToText

        processor = AutoProcessor.from_pretrained(name, size={"longest_edge": mcfg["image_longest_edge"]})
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
        model = model.to("cuda")
    else:
        raise ValueError(f"unknown model family {family!r}")
    model.config.use_cache = False
    return processor, model


def apply_lora(model, lcfg: dict, gradient_checkpointing: bool = True):
    from peft import LoraConfig, get_peft_model

    # prepare_model_for_kbit_training is not used: it casts every bf16 tensor (including the
    # unquantised vision tower) to fp32, which does not fit in 8 GB.
    for name, p in model.named_parameters():
        p.requires_grad = False
        if p.ndim == 1 and "visual" not in name and "vision" not in name and "norm" in name \
                and p.dtype == torch.bfloat16:
            p.data = p.data.float()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"], bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        raise RuntimeError("LoRA matched no modules; check lora.target_modules")
    return model


def load_adapter(model, path: str | Path):
    from peft import PeftModel

    if not (Path(path) / "adapter_config.json").exists():
        raise FileNotFoundError(f"no LoRA adapter at {path}")
    return PeftModel.from_pretrained(model, str(path), is_trainable=False)


def parameter_counts(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": round(100 * trainable / max(total, 1), 3)}


# --------------------------------------------------------------------------- data

class QADataset:
    """QA rows from generate_qa.py with their image (numbered overlay or plain RGB).

    With `depth_input="colormap"` a second image is added: the fixed-range depth colour map from
    render_depth_images.py (with the same numbered outlines for overlay questions), and one
    sentence explaining it is inserted before the answer-format instruction. Questions and
    answers are unchanged.
    """

    def __init__(self, rows: list[dict], work_dir: Path, dataset_root: Path, max_samples: int | None = None,
                 depth_input: str | None = None):
        if depth_input not in (None, "colormap"):
            raise ValueError(f"unknown depth_input {depth_input!r}")
        self.rows = rows[:max_samples] if max_samples else rows
        self.work_dir, self.dataset_root = Path(work_dir), Path(dataset_root)
        self.depth_input = depth_input

    def __len__(self) -> int:
        return len(self.rows)

    def image_path(self, row: dict) -> Path:
        return self.work_dir / row["image_overlay"] if row["image_kind"] == "overlay" else self.dataset_root / row["image_rgb"]

    def depth_path(self, row: dict) -> Path:
        if row.get("image_depth_overlay"):            # predicted-mask variants carry their own depth overlay
            return self.work_dir / row["image_depth_overlay"]
        sub = "depth_overlays" if row["image_kind"] == "overlay" else "depth_plain"
        return self.work_dir / sub / (row["scene_id"].replace("/", "__") + ".png")

    def __getitem__(self, i: int) -> dict:
        row = dict(self.rows[i])
        images = [Image.open(self.image_path(row)).convert("RGB")]
        if self.depth_input:
            from vlg.visualization.depth import DEPTH_NOTE

            p = self.depth_path(row)
            if not p.exists():
                raise FileNotFoundError(f"{p} missing; run scripts/render_depth_images.py")
            images.append(Image.open(p).convert("RGB"))
            head, sep, tail = row["prompt"].partition(" Respond with JSON only")
            row["prompt"] = f"{head} {DEPTH_NOTE}{sep}{tail}" if sep else f"{row['prompt']} {DEPTH_NOTE}"
        row["pil_images"] = images
        return row


def user_turn(images: Image.Image | list[Image.Image], prompt: str) -> list[dict]:
    images = images if isinstance(images, list) else [images]
    return [{"role": "user", "content": [*({"type": "image", "image": im} for im in images),
                                         {"type": "text", "text": prompt}]}]


def _encode(processor, conversations: list, add_generation_prompt: bool) -> dict:
    return dict(processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=add_generation_prompt,
                                              return_dict=True, return_tensors="pt",
                                              processor_kwargs={"padding": True}))


def image_token_ids(processor) -> list[int]:
    tok = processor.tokenizer
    ids = []
    for t in ("<|image_pad|>", "<image>", "<|vision_start|>", "<|vision_end|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i is not None:
            ids.append(i)
    return ids


class TrainCollator:
    """Full conversation with answer-only labels (prompt, image and padding tokens are IGNORE_INDEX)."""

    def __init__(self, processor):
        self.processor = processor
        self.skip_ids = image_token_ids(processor)

    def __call__(self, batch: list[dict]) -> dict:
        tok = self.processor.tokenizer
        tok.padding_side = "right"
        full = _encode(self.processor, [user_turn(b["pil_images"], b["prompt"]) +
                                        [{"role": "assistant", "content": [{"type": "text", "text": b["answer_text"]}]}]
                                        for b in batch], False)
        prompt = _encode(self.processor, [user_turn(b["pil_images"], b["prompt"]) for b in batch], True)
        lengths = prompt["attention_mask"].sum(dim=1).tolist()
        labels = full["input_ids"].clone()
        for i, n in enumerate(lengths):
            if not torch.equal(full["input_ids"][i, :n], prompt["input_ids"][i, :n]):
                raise RuntimeError("chat template: prompt tokens are not a prefix of the full conversation")
            labels[i, :n] = IGNORE_INDEX
        labels[full["attention_mask"] == 0] = IGNORE_INDEX
        for t in self.skip_ids:
            labels[full["input_ids"] == t] = IGNORE_INDEX
        full["labels"] = labels
        return full


class EvalCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch: list[dict]) -> tuple[dict, list[dict]]:
        self.processor.tokenizer.padding_side = "left"
        enc = _encode(self.processor, [user_turn(b["pil_images"], b["prompt"]) for b in batch], True)
        return enc, [{k: v for k, v in b.items() if k != "pil_images"} for b in batch]


def to_device(batch: dict) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.to("cuda", non_blocking=True)
            if v.is_floating_point():
                v = v.to(torch.bfloat16)
            out[k] = v
    return out


def forward_loss(model, batch: dict) -> torch.Tensor:
    inputs = to_device(batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**inputs).loss


@torch.no_grad()
def generate(model, processor, enc: dict, max_new_tokens: int) -> list[str]:
    inputs = to_device(enc)
    model.config.use_cache = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=processor.tokenizer.pad_token_id)
    return [t.strip() for t in processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)]


@torch.no_grad()
def generate_with_scores(model, processor, enc: dict, max_new_tokens: int) -> list[dict]:
    """Greedy generation that also returns the log-probability of every generated token.

    Each item: {"text": str, "tokens": [str], "logprobs": [float]}. Generation stops at the first
    end-of-sequence token, which is not included. Use `vlg.evaluation.uncertainty.answer_confidence`
    on `tokens` and `logprobs` to get the probability of the answer value.
    """
    inputs = to_device(enc)
    model.config.use_cache = True
    tok = processor.tokenizer
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, output_scores=True,
                             return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
    new_ids = out.sequences[:, inputs["input_ids"].shape[1]:]
    logp = torch.stack([torch.log_softmax(s.float(), dim=-1) for s in out.scores], dim=1)      # (B, T, V)
    chosen = logp.gather(-1, new_ids.unsqueeze(-1)).squeeze(-1)                                 # (B, T)
    results = []
    for b in range(new_ids.shape[0]):
        ids = new_ids[b].tolist()
        end = next((i for i, t in enumerate(ids) if t in (tok.eos_token_id, tok.pad_token_id)), len(ids))
        ids, lps = ids[:end], chosen[b, :end].tolist()
        results.append({"text": tok.decode(ids, skip_special_tokens=True).strip(),
                        "tokens": [tok.decode([i]) for i in ids], "logprobs": lps})
    return results
