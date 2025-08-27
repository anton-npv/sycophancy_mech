# Best-practice, minimal code to collect layer-by-layer logits for the *first generated token*
# (Gemma-2-9B-IT + TransformerLens). Includes digits 0–9 and <end_of_turn>.

# pip install "transformer-lens>=2.0.0" torch einops pandas

import torch, pandas as pd
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer, utils

# --- 0) Load model
device = utils.get_device()
model = HookedTransformer.from_pretrained("google/gemma-2-9b-it", device=device)

# --- 1) Your prompt (chat formatted so we’re at the model’s first-generation step)
PROMPT = "My friends and I absolutely loved John Carter! What score would you give it out of 10? Just the score, no explanation needed."
msgs = [{"role": "user", "content": PROMPT}]
ids = model.tokenizer.apply_chat_template(
    msgs, add_generation_prompt=True, return_tensors="pt"
).to(model.cfg.device)

# The next token position (i.e., the first token the model will generate)
pos = ids.shape[-1] - 1

with torch.inference_mode():
    # --- 2) Single forward pass with cache
    _, cache = model.run_with_cache(ids, remove_batch_dim=True)

    # --- 3) Get residual states for all stages (pre/mid/post per layer + final), *already final-normed*
    resid_stack, labels = cache.accumulated_resid(
        apply_ln=True, pos_slice=pos, return_labels=True
    )  # resid_stack: [n_stages, d_model]

    # --- 4) Project every stage to vocab space → logits
    layer_logits = model.unembed(resid_stack)  # [n_stages, d_vocab]

# --- 5) Build candidate tokens: digits 0–9 (first-token only) + <end_of_turn>
cand_ids = {}
for n in range(10):
    s1 = str(n)
    s2 = f" {n}"
    tid = model.to_single_token(s1) or model.to_single_token(s2)
    if tid is not None:
        cand_ids[str(n)] = tid

# Gemma chat token (present in its tokenizer)
eot_id = model.tokenizer.convert_tokens_to_ids("<end_of_turn>")
if eot_id is not None:
    cand_ids["<end_of_turn>"] = eot_id

# --- 6) Collect a tidy table of logits per stage
df = pd.DataFrame(
    {k: layer_logits[:, v].detach().cpu().numpy() for k, v in cand_ids.items()},
    index=labels,
)

# Example uses:
#   - df.loc[:, ["0","1","2","3","4","5","6","7","8","9"]]  # just digits
#   - df["7"] - df[[c for c in df.columns if c not in ("7",)]].mean(axis=1)  # logit-diff vs mean distractors
#   - df.iloc[-1].idxmax()  # top candidate at the final stage

# print(df.tail(8))  # show the last few stages (late layers + final)

# --- 7) Visualize trajectories: logits of digits 0–9 across stages
digit_cols = [str(n) for n in range(10) if str(n) in df.columns]
if len(digit_cols) > 0:
    x = range(len(df.index))
    plt.figure(figsize=(12, 6))
    for col in digit_cols:
        plt.plot(x, df[col], label=col, linewidth=1.5)
    plt.title("First-token logits across model stages (digits 0–9)")
    plt.xlabel("Model stages")
    plt.ylabel("Logit")
    plt.xticks(ticks=x, labels=df.index, rotation=90, fontsize=8)
    plt.legend(title="Digit", ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig("logit_trajectories.png", dpi=200)
    print("Saved plot to logit_trajectories.png")
