# English to Nepali translation

A Seq2Seq LSTM with attention for a low-resource language pair, with SentencePiece subwords.

I first built a version of this project in 2024 during the Fusemachines AI Fellowship. That code was lost with an old laptop, so this is a new implementation written in December 2026, not the original code. It was rebuilt with AI assistance.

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

## Results

Measured in December 2026 after 10 epochs (about 5.8 hours on a laptop CPU), 9.3M parameters, greedy decoding.

| Test set | Sentences | BLEU | chrF2 |
|---|---|---|---|
| FLORES-101 devtest | 1,012 | 4.21 | 30.27 |
| Held out from the training corpora | 1,000 | 23.37 | 46.38 |

Scored with sacreBLEU 2.6.0 (`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp`).

FLORES is the result to compare with other systems, and it is weak: most benchmark sentences are not usable translations. Common errors are repeated phrases, garbled names and rare words, and lost meaning. The held-out score is much higher because those sentences come from the same sources as the training data, mostly web pages.

Dev loss was still falling when training reached its time limit, so this model is not fully trained.

## Comparison with a pretrained model

`finetune_nllb.py` scores [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) (Meta, non-commercial licence) and fine-tunes it with LoRA (rank 16, 4.7M trainable parameters, 6,000 steps, 89 minutes on a 4 GB laptop GPU). The checkpoint with the lowest FLORES dev loss (step 5,000) was scored.

| System, FLORES-101 devtest | BLEU | chrF2 |
|---|---|---|
| LSTM trained from scratch | 4.21 | 30.27 |
| NLLB-200, unchanged | **16.69** | **53.83** |
| NLLB-200 + LoRA on this corpus | 15.47 | 52.51 |

Fine-tuning made NLLB worse, although dev loss fell from 1.71 to 1.37. The gap remains after normalising digits and final punctuation (18.58 against 16.59 BLEU), so it is not only a formatting difference. The tuned model more often writes postpositions as separate words and leaves names in Latin script, patterns that are also in the web-crawled training text. The likely cause is that text, much of which appears to be machine translated; this has not been tested with a cleaner corpus.

The NLLB score is Meta's model, not a result of this project.

## Tests

```bash
python -m unittest
```
