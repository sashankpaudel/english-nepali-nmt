"""Seq2Seq LSTM with dot-product attention."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK, BOS, EOS = 0, 1, 2, 3


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb=256, hidden=512, dropout=0.3):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb, padding_idx=PAD)
        self.encoder = nn.LSTM(emb, hidden // 2, batch_first=True, bidirectional=True)
        self.decoder = nn.LSTM(emb, hidden, batch_first=True)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.combine = nn.Linear(2 * hidden, emb)
        self.out = nn.Linear(emb, tgt_vocab)
        self.drop = nn.Dropout(dropout)

    def encode(self, src):
        lengths = (src != PAD).sum(1).cpu()
        packed = pack_padded_sequence(self.drop(self.src_emb(src)), lengths, batch_first=True, enforce_sorted=False)
        memory, (h, c) = self.encoder(packed)
        memory, _ = pad_packed_sequence(memory, batch_first=True, total_length=src.size(1))
        join = lambda s: torch.cat([s[0], s[1]], dim=-1).unsqueeze(0)
        return memory, (join(h).contiguous(), join(c).contiguous())

    def decode(self, tgt, memory, state, src):
        h, state = self.decoder(self.drop(self.tgt_emb(tgt)), state)
        scores = self.query(h) @ memory.transpose(1, 2)
        weights = scores.masked_fill((src == PAD).unsqueeze(1), float("-inf")).softmax(-1)
        h = torch.tanh(self.combine(torch.cat([h, weights @ memory], dim=-1)))
        return self.out(self.drop(h)), state

    def forward(self, src, tgt):
        memory, state = self.encode(src)
        return self.decode(tgt, memory, state, src)[0]

    @torch.no_grad()
    def translate(self, src, max_len=80):
        self.eval()
        memory, state = self.encode(src)
        token = torch.full((src.size(0), 1), BOS, device=src.device)
        done, out = torch.zeros(src.size(0), dtype=torch.bool, device=src.device), []
        for _ in range(max_len):
            logits, state = self.decode(token, memory, state, src)
            token = logits[:, -1].argmax(-1, keepdim=True)
            token[done] = PAD
            out.append(token)
            done |= token.squeeze(1) == EOS
            if done.all():
                break
        return torch.cat(out, 1)
