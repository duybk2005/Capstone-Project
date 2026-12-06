"""
End-to-End Full-Flow Demo: TinyStories-1Layer-21M (nanoGPT Port) + ModelSim RTL.
Runs Prompt -> Prefill -> Autoregressive Decode through BOTH:
  1. Pure FP32 PyTorch Baseline
  2. Live SystemVerilog RTL (accel_top + Tile DMA + Cyclone V SDRAM KV-Cache)
Verifies 100% bit-exactness against Golden Fixed-Point S2.5, compares text
generation quality vs FP32, and prints cycle/bandwidth hardware telemetry.
"""

import math
import os
import sys

import glob

BASE_LOCAL = r"E:\AI_local\Capstone\cache"
HF_CACHE_CANDIDATES = [
    os.path.join(BASE_LOCAL, ".hf_models"),
    BASE_LOCAL,
    os.path.expanduser(r"~\.cache\huggingface"),
]
CACHE_DIR = HF_CACHE_CANDIDATES[0]
for cand in HF_CACHE_CANDIDATES:
    if os.path.exists(cand) and glob.glob(os.path.join(cand, "**", "*TinyStories*"), recursive=True):
        CACHE_DIR = cand
        break
os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = CACHE_DIR
os.environ["HF_HUB_CACHE"] = os.path.join(CACHE_DIR, "hub") if os.path.exists(os.path.join(CACHE_DIR, "hub")) else CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HUB_CACHE"]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cosim_bridge import ModelSimCosimBridge


class TinyStoriesNanoGPTRTL(nn.Module):
    """1-Layer 16-Head (d_head=64) nanoGPT port wired to ModelSim RTL Accelerator."""

    def __init__(self, vocab_size=50257, n_embd=1024, n_head=16, block_size=1024, ln_eps=1e-5):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.d_head = n_embd // n_head

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.ln_1 = nn.LayerNorm(n_embd, eps=ln_eps)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)

        self.ln_2 = nn.LayerNorm(n_embd, eps=ln_eps)
        self.mlp_fc = nn.Linear(n_embd, 4 * n_embd, bias=True)
        self.mlp_proj = nn.Linear(4 * n_embd, n_embd, bias=True)

        self.ln_f = nn.LayerNorm(n_embd, eps=ln_eps)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)).view(1, 1, block_size, block_size),
        )

    @staticmethod
    def gelu_new(x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

    def forward_fp32(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        h = self.ln_1(x)

        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        q = q.view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.d_head).transpose(1, 2)

        # GPT-Neo TinyStories uses unscaled Q*K^T (scale_en = 0)
        att = q @ k.transpose(-2, -1)
        att = att.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
        att = F.softmax(att, dim=-1)
        o_heads = att @ v

        y = o_heads.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_embd)
        x = x + self.c_proj(y)
        x = x + self.mlp_proj(self.gelu_new(self.mlp_fc(self.ln_2(x))))
        return self.lm_head(self.ln_f(x))

    def forward_rtl_step(
        self,
        new_ids: torch.Tensor,
        past_len: int,
        is_decode: bool,
        bridge: ModelSimCosimBridge,
    ) -> torch.Tensor:
        bsz, new_len = new_ids.shape
        assert bsz == 1
        pos = torch.arange(past_len, past_len + new_len, dtype=torch.long, device=new_ids.device).unsqueeze(0)
        x = self.wte(new_ids) + self.wpe(pos)
        h = self.ln_1(x)

        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        q = q.view(1, new_len, self.n_head, self.d_head).transpose(1, 2)[0]
        k = k.view(1, new_len, self.n_head, self.d_head).transpose(1, 2)[0]
        v = v.view(1, new_len, self.n_head, self.d_head).transpose(1, 2)[0]

        # Offload Attention + Persistent SDRAM KV-Cache to ModelSim RTL!
        o_np, _ = bridge.run_attention_step(
            q.detach().cpu().numpy(),
            k.detach().cpu().numpy(),
            v.detach().cpu().numpy(),
            past_len=past_len,
            is_decode=is_decode,
        )
        o_heads = torch.from_numpy(o_np).unsqueeze(0).to(device=new_ids.device, dtype=x.dtype)

        y = o_heads.transpose(1, 2).contiguous().view(1, new_len, self.n_embd)
        x = x + self.c_proj(y)
        x = x + self.mlp_proj(self.gelu_new(self.mlp_fc(self.ln_2(x))))
        return self.lm_head(self.ln_f(x))


def load_hf_weights(hf_model, ngpt_model: TinyStoriesNanoGPTRTL):
    sd = hf_model.state_dict()
    with torch.no_grad():
        ngpt_model.wte.weight.copy_(sd["transformer.wte.weight"])
        ngpt_model.wpe.weight.copy_(sd["transformer.wpe.weight"])
        ngpt_model.ln_1.weight.copy_(sd["transformer.h.0.ln_1.weight"])
        ngpt_model.ln_1.bias.copy_(sd["transformer.h.0.ln_1.bias"])

        wq = sd["transformer.h.0.attn.attention.q_proj.weight"]
        wk = sd["transformer.h.0.attn.attention.k_proj.weight"]
        wv = sd["transformer.h.0.attn.attention.v_proj.weight"]
        ngpt_model.c_attn.weight.copy_(torch.cat([wq, wk, wv], dim=0))

        ngpt_model.c_proj.weight.copy_(sd["transformer.h.0.attn.attention.out_proj.weight"])
        ngpt_model.c_proj.bias.copy_(sd["transformer.h.0.attn.attention.out_proj.bias"])
        ngpt_model.ln_2.weight.copy_(sd["transformer.h.0.ln_2.weight"])
        ngpt_model.ln_2.bias.copy_(sd["transformer.h.0.ln_2.bias"])
        ngpt_model.mlp_fc.weight.copy_(sd["transformer.h.0.mlp.c_fc.weight"])
        ngpt_model.mlp_fc.bias.copy_(sd["transformer.h.0.mlp.c_fc.bias"])
        ngpt_model.mlp_proj.weight.copy_(sd["transformer.h.0.mlp.c_proj.weight"])
        ngpt_model.mlp_proj.bias.copy_(sd["transformer.h.0.mlp.c_proj.bias"])
        ngpt_model.ln_f.weight.copy_(sd["transformer.ln_f.weight"])
        ngpt_model.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
        ngpt_model.lm_head.weight.copy_(sd["lm_head.weight"])


def main():
    model_id = "roneneldan/TinyStories-1Layer-21M"
    # 36-token prompt (> 32 tokens to exercise real Multi-Tile Prefill + Partial Tile on RTL!)
    prompt = (
        "Once upon a time, in a sunny green meadow under the tall oak tree, "
        "there was a little girl named Lily who loved to play with her small red ball every morning."
    )
    max_new_tokens = 8

    print("=" * 96)
    print("  WEEK 4 END-TO-END CO-SIMULATION: TinyStories-1Layer-21M (nanoGPT) <-> SystemVerilog RTL")
    print("=" * 96)

    snap_matches = glob.glob(
        os.path.join(CACHE_DIR, "**", "models--roneneldan--TinyStories-1Layer-21M", "snapshots", "*"),
        recursive=True,
    )
    load_src = snap_matches[0] if snap_matches else model_id
    print(f"[Model Source] {load_src}")
    tokenizer = AutoTokenizer.from_pretrained(load_src)
    hf_model = AutoModelForCausalLM.from_pretrained(load_src)
    hf_model.eval()

    model = TinyStoriesNanoGPTRTL(
        vocab_size=hf_model.config.vocab_size,
        n_embd=hf_model.config.hidden_size,
        n_head=hf_model.config.num_heads,
        block_size=hf_model.config.max_position_embeddings,
        ln_eps=hf_model.config.layer_norm_epsilon,
    )
    load_hf_weights(hf_model, model)
    model.eval()

    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    prompt_len = prompt_ids.shape[1]
    print(f"[Input Prompt] ({prompt_len} tokens): \"{prompt}\"")

    # 1. Pure FP32 Baseline Generation
    fp32_seq = prompt_ids.clone()
    with torch.no_grad():
        logits_fp32_pre = model.forward_fp32(fp32_seq)
        next_fp32 = logits_fp32_pre[:, -1:, :].argmax(dim=-1)
        fp32_seq = torch.cat([fp32_seq, next_fp32], dim=1)
        for _ in range(max_new_tokens - 1):
            logits_fp32 = model.forward_fp32(fp32_seq)
            next_fp32 = logits_fp32[:, -1:, :].argmax(dim=-1)
            fp32_seq = torch.cat([fp32_seq, next_fp32], dim=1)

    # 2. Live ModelSim RTL + SDRAM KV-Cache Generation (scale_en=False for GPT-Neo)
    rtl_seq = prompt_ids.clone()
    with torch.no_grad(), ModelSimCosimBridge(scale_en=False, verify_golden=True) as bridge:
        # Phase 1: Multi-Tile Prefill
        logits_rtl_pre = model.forward_rtl_step(rtl_seq, past_len=0, is_decode=False, bridge=bridge)
        cos_pre = F.cosine_similarity(
            logits_fp32_pre[:, -1, :].flatten(), logits_rtl_pre[:, -1, :].flatten(), dim=0
        ).item()
        next_rtl = logits_rtl_pre[:, -1:, :].argmax(dim=-1)
        rtl_seq = torch.cat([rtl_seq, next_rtl], dim=1)

        # Phase 2: Autoregressive Decode Steps (Appending 1 token/step into SDRAM KV-Cache)
        for step in range(max_new_tokens - 1):
            cur_past = prompt_len + step
            logits_rtl_dec = model.forward_rtl_step(next_rtl, past_len=cur_past, is_decode=True, bridge=bridge)
            next_rtl = logits_rtl_dec[:, -1:, :].argmax(dim=-1)
            rtl_seq = torch.cat([rtl_seq, next_rtl], dim=1)

        history = list(bridge.history)

    fp32_gen_text = tokenizer.decode(fp32_seq[0, prompt_len:].tolist())
    rtl_gen_text = tokenizer.decode(rtl_seq[0, prompt_len:].tolist())
    total_bit_errs = sum(t.bit_errors_vs_golden for t in history)

    print("-" * 96)
    print(f"[FP32 Continuation] : {fp32_gen_text!r}")
    print(f"[RTL  Continuation] : {rtl_gen_text!r}")
    print(f"[Prefill Logit Cos] : {cos_pre:.6f} | RTL vs Python Golden S2.5 Bit-Errors: {total_bit_errs}")
    print("-" * 96)
    print("  Step            | CacheLen | Total Cyc (16H) | Avg Cyc/Head | KV_Wr Cyc | DMA_Rd Cyc | Comp Cyc | SDRAM Rd/Wr (B)")
    print("------------------+----------+-----------------+--------------+-----------+------------+----------+-----------------")
    for idx, t in enumerate(history):
        tag = f"PREFILL (N={t.new_len})" if not t.is_decode else f"DECODE  #{idx:02d}"
        cache_len = t.past_len + t.new_len
        avg_cyc = t.total_cycles // t.n_heads
        print(
            f"  {tag:<15} | {cache_len:8d} | {t.total_cycles:15,d} | {avg_cyc:12,d} | "
            f"{t.kv_wr_cycles:9,d} | {t.dma_rd_cycles:10,d} | {t.compute_cycles:8,d} | "
            f"{t.sdram_rd_bytes:7,d} / {t.sdram_wr_bytes:<6,d}"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
