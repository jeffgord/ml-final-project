# Calvet & Toledano cross-attention, window tokens (T2)

Calvet & Toledano's token-level cross-attention model ("Cross-modal Attention Architectures for Language-Based Audio Retrieval", DCASE 2025 workshop, Section 2), on T1's encoders. Code: [models/calvet.py](../../models/calvet.py), registered as `calvet_windows`. Named after the paper rather than "cross-attention" because it is one specific, minimal head; other cross-attention heads (e.g. a full transformer layer) get their own names.

- **Audio tokens:** PaSST's clip embedding (mean of CLS and distillation tokens) for each 10 s window, so 3 tokens per 30 s clip, 768-dim. Windows past the end of the clip are masked out. These are the same window embeddings T1 averages.
- **Text tokens:** RoBERTa-large's output for every caption token (lowercased, punctuation removed, max 32 tokens, as in T1 and the paper), 1024-dim. Padding is masked out.
- **Head (`CalvetHead`):** caption tokens are the queries, audio tokens the keys and values. Q, K and V are projected to 1024 dims (eqs. 1–3), go through standard 8-head attention (eqs. 4–5) and one more linear layer (eq. 6), giving one output H_i per caption token. The score is the mean over caption tokens of the cosine between the RoBERTa token T_i and H_i (eq. 7). One layer, with no residual connection, layer norm or feed-forward block, as in the paper. Parameter names follow the paper's symbols.
- **Our choices where the paper is silent:** masking of padded caption tokens and empty audio windows, which PaSST output is the window token (the paper says only "one token embedding approximately every 10 seconds"), and biases in the linear layers (PyTorch's default).

Unlike T1, `score` is not a dot product: it runs the attention for every caption–clip pair. To limit memory it scores 128 clips at a time (`AUDIO_CHUNK`).

`encode_audio` and `encode_text` return token sequences with padding set to zero, and `score` rebuilds the masks from the zero rows, because `utils/evaluate.py` passes one tensor per side.

## Training and evaluation

Same as T1 (recipe 1, settings in [primus.md](primus.md)), with the model name changed:

```bash
sbatch slurm/train.sbatch calvet_windows t2_recipe1
```
```bash
sbatch slurm/evaluate.sbatch --model calvet_windows --checkpoint checkpoints/t2_recipe1/best.pt --record
```

For comparison, the paper's Clotho-only results (mAP@10 on the original captions, its Table 1): dual encoder 30.41, token-level attention 29.58, sentence-level attention 29.43. Their Clotho-only recipe is close to our recipe 1 but not identical (cosine decay over 10 epochs).

## Checks

- On CPU with random weights and stub encoders (Dec 7): `CalvetHead` matches a slow per-pair implementation of eqs. 1–7 to 2e-8, ignores whatever values sit in padded positions, gives identical scores with any `AUDIO_CHUNK`, and passes gradients to its parameters. `encode_audio` keeps 3 tokens for a 30 s clip and 2 for a 15 s one. The text side (tokenizer and RoBERTa) was not run.
- Not yet measured: GPU memory and time per training step, and test scoring time.
