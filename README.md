# English to Nepali translation

A Seq2Seq LSTM with attention for a low-resource language pair, with SentencePiece subwords.

I first built a version of this project in 2024 during the Fusemachines AI Fellowship. That code was lost with an old laptop, so this is a new implementation written in December 2026, not the original code.

## Use

```bash
pip install -r requirements.txt
```

```bash
python train.py --src train.en --tgt train.ne
```

Both files hold one sentence per line, in the same order. Duplicate pairs are removed, and no test sentence also appears in training. The script reports BLEU and chrF on the test set.

No BLEU score has been recorded yet for this version.

## Tests

```bash
python -m unittest
```
