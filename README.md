# English to Nepali translation

A Seq2Seq LSTM with attention for a low-resource language pair, with SentencePiece subwords.

I first built a version of this project in 2024 during the Fusemachines AI Fellowship. That code was lost with an old laptop, so this is a new implementation written in December 2026, not the original code.

## Use

```bash
pip install -r requirements.txt
```

1. Put each raw corpus in its own folder as `text.en` and `text.ne`. This version uses CCAligned, GlobalVoices and TED2020 from [OPUS](https://opus.nlpl.eu), with [FLORES-101](https://github.com/facebookresearch/flores) for testing.
2. Clean the text. Any pair that appears in the benchmark is removed.

```bash
python prepare.py data/raw/GlobalVoices data/raw/TED2020 data/raw/CCAligned \
  --held-out flores/eng.dev flores/npi.dev flores/eng.devtest flores/npi.devtest
```

3. Train. The best epoch is chosen on FLORES dev, and FLORES devtest is scored once at the end.

```bash
python train.py --src data/train.en --tgt data/train.ne \
  --dev flores/eng.dev flores/npi.dev --test flores/eng.devtest flores/npi.devtest
```

Run the same command again to resume. Cleaning keeps 177,175 of 494,270 raw pairs.

No BLEU score has been recorded yet for this version.

## Tests

```bash
python -m unittest
```
