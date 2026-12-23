"""Score NLLB-200 on English to Nepali, or fine-tune it with LoRA on a small GPU.

score:  python finetune_nllb.py score --model DIR --pairs EN NE [--adapter DIR]
train:  python finetune_nllb.py train --model DIR --src EN --tgt NE --dev EN NE
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SRC, TGT = "eng_Latn", "npi_Deva"


def read(path):
    return [x.strip() for x in Path(path).read_text(encoding="utf8").splitlines()]


def pairs_from(en, ne):
    a, b = read(en), read(ne)
    if len(a) != len(b):
        raise ValueError("files are not aligned")
    return list(zip(a, b))


def load(path, adapter=None, trainable=False):
    tok = AutoTokenizer.from_pretrained(path, src_lang=SRC, tgt_lang=TGT)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return tok, model.to("cuda")


def encode(tok, chunk, max_len=128):
    x = tok([s for s, _ in chunk], text_target=[t for _, t in chunk], padding=True, truncation=True,
            max_length=max_len, return_tensors="pt")
    x["labels"][x["labels"] == tok.pad_token_id] = -100
    return x.to("cuda")


def token_loss(model, x):
    """Summed loss over real target tokens. Skipping padding keeps the 256,000-word output layer small."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    labels = x["labels"]
    start = torch.full_like(labels[:, :1], base.config.decoder_start_token_id)
    dec = torch.cat([start, labels[:, :-1]], 1).masked_fill_(torch.cat([start, labels[:, :-1]], 1) == -100, base.config.pad_token_id)
    hidden = base.model(input_ids=x["input_ids"], attention_mask=x["attention_mask"], decoder_input_ids=dec,
                        use_cache=False).last_hidden_state
    keep = labels != -100
    return torch.nn.functional.cross_entropy(base.lm_head(hidden[keep]).float(), labels[keep], reduction="sum"), int(keep.sum())


@torch.no_grad()
def translate(tok, model, sentences, batch=16, beams=4):
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: -len(sentences[i]))
    out = [""] * len(sentences)
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        x = tok([sentences[j] for j in ids], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(TGT), num_beams=beams, max_new_tokens=200)
        for j, text in zip(ids, tok.batch_decode(y, skip_special_tokens=True)):
            out[j] = text
    return out


def score(hyp, ref):
    import sacrebleu

    bleu, chrf = sacrebleu.metrics.BLEU(), sacrebleu.metrics.CHRF()
    return f"{bleu.corpus_score(hyp, [ref])}  {chrf.corpus_score(hyp, [ref])}  {bleu.get_signature()}"


@torch.no_grad()
def dev_loss(tok, model, pairs, batch=4):
    model.eval()
    total = count = 0
    for i in range(0, len(pairs), batch):
        x = encode(tok, pairs[i:i + batch], 256)
        loss, n = token_loss(model, x)
        total += loss.item()
        count += n
    return total / count


def train(a):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    out, state = a.out, a.out / "state.pt"
    out.mkdir(parents=True, exist_ok=True)
    pairs, dev = pairs_from(a.src, a.tgt), pairs_from(*a.dev)
    resume = state.exists() and not a.time_only
    tok, model = load(a.model, out / "last" if resume else None, True)
    if not resume:
        model = get_peft_model(model, LoraConfig(task_type="SEQ_2_SEQ_LM", r=a.rank, lora_alpha=2 * a.rank,
                                                lora_dropout=0.05, target_modules=["q_proj", "v_proj", "k_proj", "out_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    model.config.use_cache = False
    opt = torch.optim.AdamW(params, a.lr)
    step, best, spent = 0, float("inf"), 0.0
    if resume:
        c = torch.load(state, map_location="cpu")
        opt.load_state_dict(c["opt"])
        step, best, spent = c["step"], c["best"], c["spent"]
        print("resuming at step", step, flush=True)
    elif not a.time_only:
        best = dev_loss(tok, model, dev)
        print(f"step 0  dev {best:.4f}  (unchanged NLLB)", flush=True)
        model.save_pretrained(out / "best")
    print(f"pairs {len(pairs)}  trainable {sum(p.numel() for p in params):,}", flush=True)
    start, last, running, n = time.time(), time.time(), 0.0, 0
    while step < a.steps:
        epoch, pos = divmod(step * a.batch, len(pairs) // a.batch * a.batch)
        rng = random.Random(epoch)
        order = rng.sample(pairs, len(pairs))
        for i in range(pos, len(order) - a.batch + 1, a.batch):
            model.train()
            lr = a.lr * min(1, (step + 1) / 200) * max(0.05, 0.5 * (1 + math.cos(math.pi * step / a.steps)))
            for g in opt.param_groups:
                g["lr"] = lr
            group = sorted(order[i:i + a.batch], key=lambda p: len(p[1]))
            parts = [encode(tok, group[k:k + a.micro]) for k in range(0, a.batch, a.micro)]
            tokens = sum(int((x["labels"] != -100).sum()) for x in parts)
            value_sum = 0.0
            for x in parts:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = token_loss(model, x)
                (loss / tokens).backward()
                value_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            running, n, step = running + value_sum / tokens, n + 1, step + 1
            if a.time_only and step == a.time_only:
                print(f"{(time.time() - start) / step:.3f} s per step  loss {running / n:.3f}  "
                      f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
                return
            if step % a.every == 0 or step == a.steps:
                value = dev_loss(tok, model, dev)
                spent += time.time() - last
                last = time.time()
                print(f"step {step}  train {running / n:.4f}  dev {value:.4f}  {spent / 60:.0f} min", flush=True)
                running = n = 0
                if value < best:
                    best = value
                    model.save_pretrained(out / "best")
                model.save_pretrained(out / "last")
                torch.save({"opt": opt.state_dict(), "step": step, "best": best, "spent": spent}, state)
            if step == a.steps:
                break
    (out / "done.json").write_text(json.dumps({"steps": step, "best_dev_loss": best, "minutes": spent / 60}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["score", "train"])
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--pairs", nargs=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save", type=Path)
    p.add_argument("--src")
    p.add_argument("--tgt")
    p.add_argument("--dev", nargs=2)
    p.add_argument("--out", type=Path, default=Path("runs/nllb"))
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=8, help="sentences on the GPU at once")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--time-only", type=int, default=0)
    a = p.parse_args()
    if a.mode == "train":
        return train(a)
    pairs = pairs_from(*a.pairs)[:a.limit or None]
    tok, model = load(a.model, a.adapter)
    start = time.time()
    hyp = translate(tok, model, [s for s, _ in pairs])
    if a.save:
        a.save.write_text("\n".join(hyp) + "\n", encoding="utf8")
    print(f"{len(pairs)} sentences  {score(hyp, [t for _, t in pairs])}  {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
