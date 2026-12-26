# What does a low-rank update forget?

Measure adaptation and forgetting in a small NumPy language model, with a separate local LoRA training script.

```mermaid
flowchart LR
  A["Frozen weights"] --> B["Rank-two update"] --> C["Measure both corpora"]
```

## Run the example

Use Python 3.11 or 3.12 from the repository root.

```bash
python3 -m pip install -r requirements.txt
python3 adapter.py
```

The CPU experiment learns a rank-two update to a frozen bigram model with 100 base weights. It trains 40 additional scalars with full-batch gradient descent. The two synthetic corpora pair colours with different objects.

| Cross-entropy in nats per token | Before | After 350 steps |
| --- | ---: | ---: |
| Target corpus | 1.3309 | 0.3194 |
| Original corpus | 0.5662 | 3.1869 |

The target corpus improves while performance on the original corpus deteriorates. Both measurements use toy training sequences. They tell us nothing about held-out LLM performance. Try `python3 adapter.py --rank 1 --save rank1.npz` and compare.

## Optional transformer training

Use a separate environment and a trusted local causal language model with safetensors weights, an EOS token, and `q_proj` and `v_proj` layers. Review the model license first.

```bash
python3 -m pip install -r optional.txt
python3 finetune.py /path/to/local/checkpoint sample.jsonl adapters --epochs 1
```

The script masks prompt tokens, trains rank-four LoRA adapters and saves them in a new folder. Examples are limited to 256 tokens, one row per step. The supplied three examples exercise the input format only. The tests cover numerical gradients, frozen weights and token masking. Full transformer training requires separate verification with your chosen model.

## Example output

```text
Trainable scalars: 40. Frozen scalars: 100.
Target loss: 1.3309 -> 0.3194
Original loss: 0.5662 -> 3.1869
```

## Run tests

```bash
python3 -m unittest discover -v
```
