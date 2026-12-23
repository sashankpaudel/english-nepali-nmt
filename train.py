"""Train on parallel text files (one sentence per line) and report BLEU and chrF on a held-out test set."""
import argparse
import random
import time
from pathlib import Path

import sentencepiece as spm
import torch
from torch import nn

from model import BOS, EOS, PAD, UNK, Seq2Seq


def read_pairs(src, tgt, max_words=60):
    a, b = (Path(p).read_text(encoding="utf8").splitlines() for p in (src, tgt))
    if len(a) != len(b):
        raise ValueError(f"files are not aligned: {len(a)} and {len(b)} lines")
    pairs = {(x.strip(), y.strip()) for x, y in zip(a, b)}
    return sorted(p for p in pairs if all(p) and max(len(s.split()) for s in p) <= max_words)


def split(pairs, held_out, seed=0):
    """Split by source sentence, so no test sentence also appears in training."""
    sources = sorted({s for s, _ in pairs})
    random.Random(seed).shuffle(sources)
    test, dev = set(sources[:held_out]), set(sources[held_out:2 * held_out])
    pick = lambda keep: [p for p in pairs if keep(p[0])]
    return pick(lambda s: s not in test and s not in dev), pick(dev.__contains__), pick(test.__contains__)


def tokenizer(sentences, prefix, vocab):
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences), model_prefix=str(prefix), vocab_size=vocab, hard_vocab_limit=False,
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS, character_coverage=1.0, minloglevel=2)
    return spm.SentencePieceProcessor(model_file=f"{prefix}.model")


def pad(seqs, device):
    return nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=PAD).to(device)


def batches(pairs, sp_src, sp_tgt, size, device, shuffle=True):
    """Yield padded batches. Training batches group sentences of similar length to waste less padding."""
    if shuffle:
        order = random.sample(pairs, len(pairs))
        pools = [sorted(order[i:i + 50 * size], key=lambda p: len(p[0])) for i in range(0, len(order), 50 * size)]
        chunks = [pool[i:i + size] for pool in pools for i in range(0, len(pool), size)]
        random.shuffle(chunks)
    else:
        chunks = [pairs[i:i + size] for i in range(0, len(pairs), size)]
    for chunk in chunks:
        yield (pad([sp_src.encode(s) + [EOS] for s, _ in chunk], device),
               pad([[BOS] + sp_tgt.encode(t) + [EOS] for _, t in chunk], device))


def run_epoch(model, data, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    total = tokens = 0
    with torch.set_grad_enabled(optimizer is not None):
        for src, tgt in data:
            logits = model(src, tgt[:, :-1])
            n = (tgt[:, 1:] != PAD).sum().item()
            loss = loss_fn(logits.flatten(0, 1), tgt[:, 1:].flatten())
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total, tokens = total + loss.item() * n, tokens + n
    return total / tokens


def translate(model, sentences, sp_src, sp_tgt, device, size=64):
    out = []
    for i in range(0, len(sentences), size):
        ids = model.translate(pad([sp_src.encode(s) + [EOS] for s in sentences[i:i + size]], device))
        for row in ids.tolist():
            row = row[:row.index(EOS)] if EOS in row else row
            out.append(sp_tgt.decode([t for t in row if t > EOS]))
    return out


def read_benchmark(src, tgt):
    a, b = (Path(p).read_text(encoding="utf8").splitlines() for p in (src, tgt))
    if len(a) != len(b):
        raise ValueError("benchmark files are not aligned")
    return [(x.strip(), y.strip()) for x, y in zip(a, b)]


def score(name, model, pairs, sp_src, sp_tgt, device, out):
    import sacrebleu

    hyp, ref = translate(model, [s for s, _ in pairs], sp_src, sp_tgt, device), [[t for _, t in pairs]]
    (out / f"{name}.txt").write_text("\n".join(hyp) + "\n", encoding="utf8")
    bleu, chrf = sacrebleu.metrics.BLEU(), sacrebleu.metrics.CHRF()
    print(f"{name} ({len(pairs)} sentences)  {bleu.corpus_score(hyp, ref)}  {chrf.corpus_score(hyp, ref)}")
    print("  ", bleu.get_signature(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="English training file")
    p.add_argument("--tgt", required=True, help="Nepali training file")
    p.add_argument("--dev", nargs=2, metavar=("EN", "NE"), help="benchmark files used to pick the best epoch")
    p.add_argument("--test", nargs=2, metavar=("EN", "NE"), help="benchmark files scored once, at the end")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--held-out", type=int, default=1000)
    p.add_argument("--hours", type=float, default=0, help="start no new epoch that would pass this limit")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--time-only", type=int, default=0, metavar="N", help="time N batches and stop")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    random.seed(0)
    torch.manual_seed(0)
    device, out = "cuda" if torch.cuda.is_available() else "cpu", a.out
    out.mkdir(exist_ok=True)
    train, dev, test = split(read_pairs(a.src, a.tgt), a.held_out)
    select = read_benchmark(*a.dev) if a.dev else dev
    print(f"train {len(train)}  dev {len(dev)}  test {len(test)}  epoch chosen on {'benchmark' if a.dev else 'dev'}", flush=True)
    if (out / "ne.model").exists():
        sp_src, sp_tgt = (spm.SentencePieceProcessor(model_file=str(out / f"{x}.model")) for x in ("en", "ne"))
    else:
        sp_src = tokenizer([s for s, _ in train], out / "en", a.vocab)
        sp_tgt = tokenizer([t for _, t in train], out / "ne", a.vocab)
    model = Seq2Seq(len(sp_src), len(sp_tgt)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    print(f"parameters {sum(x.numel() for x in model.parameters()):,}", flush=True)
    if a.time_only:
        data = batches(train, sp_src, sp_tgt, a.batch, device)
        run_epoch(model, (next(data) for _ in range(5)), loss_fn, optimizer)
        start = time.time()
        run_epoch(model, (next(data) for _ in range(a.time_only)), loss_fn, optimizer)
        per = (time.time() - start) / a.time_only
        print(f"{per:.3f} s per batch, about {per * len(train) / a.batch / 60:.0f} min per epoch")
        return
    first, best, bad, spent = 1, float("inf"), 0, 0.0
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(c["model"])
        optimizer.load_state_dict(c["optimizer"])
        first, best, bad, spent = c["epoch"] + 1, c["best"], c["bad"], c["spent"]
        print("resuming at epoch", first, flush=True)
    longest = 0.0
    for epoch in range(first, a.epochs + 1):
        if a.hours and spent + longest > a.hours * 3600:
            print("time limit reached")
            break
        random.seed(epoch)
        start = time.time()
        tr = run_epoch(model, batches(train, sp_src, sp_tgt, a.batch, device), loss_fn, optimizer)
        va = run_epoch(model, batches(select, sp_src, sp_tgt, a.batch, device, False), loss_fn)
        longest = max(longest, time.time() - start)
        spent += time.time() - start
        print(f"epoch {epoch}  train {tr:.3f}  dev {va:.3f}  {(time.time() - start) / 60:.1f} min", flush=True)
        if va < best:
            best, bad = va, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            for g in optimizer.param_groups:
                g["lr"] /= 2
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "best": best,
                    "bad": bad, "spent": spent}, out / "last.pt")
        if bad == 3:
            print("no improvement for three epochs")
            break
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    score("held_out", model, test, sp_src, sp_tgt, device, out)
    if a.test:
        score("benchmark", model, read_benchmark(*a.test), sp_src, sp_tgt, device, out)


if __name__ == "__main__":
    main()
