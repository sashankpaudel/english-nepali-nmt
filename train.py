"""Train on parallel text files (one sentence per line) and report BLEU and chrF on a held-out test set."""
import argparse
import random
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
    order = random.sample(pairs, len(pairs)) if shuffle else pairs
    for i in range(0, len(order), size):
        chunk = order[i:i + size]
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="English text file")
    p.add_argument("--tgt", required=True, help="Nepali text file")
    p.add_argument("--out", default="runs")
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--held-out", type=int, default=1000)
    a = p.parse_args()
    import sacrebleu

    random.seed(0)
    torch.manual_seed(0)
    device, out = "cuda" if torch.cuda.is_available() else "cpu", Path(a.out)
    out.mkdir(exist_ok=True)
    train, dev, test = split(read_pairs(a.src, a.tgt), a.held_out)
    print(f"train {len(train)}  dev {len(dev)}  test {len(test)}")
    sp_src = tokenizer([s for s, _ in train], out / "en", a.vocab)
    sp_tgt = tokenizer([t for _, t in train], out / "ne", a.vocab)
    model = Seq2Seq(len(sp_src), len(sp_tgt)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    loss_fn, best = nn.CrossEntropyLoss(ignore_index=PAD), float("inf")
    for epoch in range(1, a.epochs + 1):
        tr = run_epoch(model, batches(train, sp_src, sp_tgt, a.batch, device), loss_fn, optimizer)
        va = run_epoch(model, batches(dev, sp_src, sp_tgt, a.batch, device, False), loss_fn)
        print(f"epoch {epoch}  train {tr:.3f}  dev {va:.3f}", flush=True)
        if va < best:
            best = va
            torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    hyp, ref = translate(model, [s for s, _ in test], sp_src, sp_tgt, device), [[t for _, t in test]]
    (out / "test_output.txt").write_text("\n".join(hyp), encoding="utf8")
    print(sacrebleu.corpus_bleu(hyp, ref), sacrebleu.corpus_chrf(hyp, ref), sep="\n")


if __name__ == "__main__":
    main()
