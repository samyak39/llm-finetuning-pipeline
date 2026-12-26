"""Optional offline Hugging Face LoRA training on prompt/completion JSONL."""
import argparse
import json
from pathlib import Path


def encode(tok, row, limit=256):
    prompt = tok.encode(row["prompt"] + "\n", add_special_tokens=False)
    answer = tok.encode(row["completion"], add_special_tokens=False)
    if not prompt or not answer or tok.eos_token_id is None:
        raise ValueError("Each example needs a prompt, answer and tokenizer EOS")
    answer.append(tok.eos_token_id)
    if len(prompt) + len(answer) > limit:
        raise ValueError("Shorten the example or increase the token budget")
    return prompt + answer, [-100] * len(prompt) + answer


def main():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    args = p.parse_args()
    if not args.checkpoint.is_dir() or args.epochs < 1 or args.output.exists():
        p.error("Use a local model, positive epoch count and new output path")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    rows = [encode(tok, json.loads(line)) for line in args.data.read_text().splitlines()
            if line.strip()]
    if not rows:
        p.error("No training rows")
    lm = AutoModelForCausalLM.from_pretrained(str(args.checkpoint), local_files_only=True,
                                            use_safetensors=True)
    config = LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8,
                        target_modules=["q_proj", "v_proj"])
    model = get_peft_model(lm, config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    for epoch in range(args.epochs):
        total = 0.0
        for ids, labels in rows:
            optimizer.zero_grad()
            loss = model(input_ids=torch.tensor([ids], device=device),
                         labels=torch.tensor([labels], device=device)).loss
            if not torch.isfinite(loss):
                raise ValueError("Training diverged")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1} | mean training loss {total/len(rows):.4f}")
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(args.output))


if __name__ == "__main__":
    main()
