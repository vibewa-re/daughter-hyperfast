"""Verify DaughterCUDA numerical accuracy & exact window-reset semantics against daughter.py (float64)."""
import os
import sys
import math
import time
import statistics
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "daughter-eim1")
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, ROOT)

from daughter import Daughter
from daughter_cuda import DaughterCUDA


@torch.no_grad()
def ref_greedy_generate(m: Daughter, text: str, n: int) -> str:
    ids, window = m.encode(text), []
    for i in ids[:-1]:
        window = m._push(window, i)
    nxt = ids[-1]
    for _ in range(n):
        window = m._push(window, nxt)
        lp = m.forward(torch.tensor([window]))[0, -1]
        lp[1] = -torch.inf
        nxt = int(lp.argmax().item())
        ids.append(nxt)
    return m.decode(ids)


def main():
    ref64 = Daughter.load(MODEL_DIR, dtype=torch.float64)
    eng = DaughterCUDA(MODEL_DIR)

    print("=== 1. Verify encode/decode parity ===")
    test_str = "~今夜的月亮。誰繡他也在。還愛？ABC\n詩"
    assert ref64.encode(test_str) == eng.encode(test_str), "encode mismatch!"
    assert ref64.decode(ref64.encode(test_str)) == eng.decode(eng.encode(test_str)), "decode mismatch!"
    print("PASS: encode/decode exact match (including unknown chars & newlines)")

    print("\n=== 2. Verify forward() log-probabilities vs daughter.py (float64) ===")
    prompts = [
        "~今夜的月",
        "~今夜的月亮。誰繡他也在。還愛。一年一年一年一年，人間",
        ("~今夜的月亮。誰繡他也在。還愛。ABC一年一年" * 10)[:128],
    ]
    for idx, p in enumerate(prompts):
        ids = ref64.encode(p)
        with torch.no_grad():
            ref_lp = ref64.forward(torch.tensor([ids]))[0]  # [T, 384] float64
        for prec in ("fp32", "fp16", "fp16_tc", "ptx_tc"):
            out_arr, kms = eng.forward_ids([ids], precision=prec)
            got = torch.tensor(list(out_arr), dtype=torch.float64).view(len(ids), 384)
            diff = (got - ref_lp).abs()
            kl = (ref_lp.exp() * (ref_lp - got)).sum(-1).max().item()
            print(
                f"  Prompt {idx} (T={len(ids):3d}) [{prec}]: "
                f"max_abs={diff.max().item():.3e}, mean_abs={diff.mean().item():.3e}, "
                f"max_KL={kl:.3e}, kernel={kms:.3f} ms"
            )
            if prec == "fp32":
                assert diff.max().item() < 2e-5, f"FP32 diff too high: {diff.max().item()}"
            else:
                assert kl < 1e-5, f"FP16 KL too high: {kl}"

    print("\n=== 3. Verify batched forward() (B=8, T=128) ===")
    torch.manual_seed(123)
    rand_ids = torch.randint(0, 384, (8, 128))
    with torch.no_grad():
        ref_b = ref64.forward(rand_ids)
    for prec in ("fp32", "fp16", "fp16_tc", "ptx_tc"):
        out_arr, kms = eng.forward_ids(rand_ids.tolist(), precision=prec)
        got = torch.tensor(list(out_arr), dtype=torch.float64).view(8, 128, 384)
        diff = (got - ref_b).abs()
        kl = (ref_b.exp() * (ref_b - got)).sum(-1).max().item()
        print(
            f"  Batch(B=8, T=128) [{prec}]: max_abs={diff.max().item():.3e}, "
            f"max_KL={kl:.3e}, kernel={kms:.3f} ms"
        )
        if prec == "fp32":
            assert diff.max().item() < 2e-5

    print("\n=== 4. Verify Greedy Autoregressive Decode Across Multiple 128->64 Window Resets ===")
    for label, prompt, n in [
        ("short (n=80)", "~今夜的月", 80),
        ("window-crossing (n=260, 3 resets)", "~今夜的月", 260),
        ("long-prompt > 128 (P=140, n=100)", ("~今夜的月亮。誰繡他也在。還愛。" * 10)[:140], 100),
    ]:
        ref_txt = ref_greedy_generate(ref64, prompt, n)
        for prec in ("fp32", "fp16", "fp16_tc", "ptx_b1", "ptx_tc"):
            got_txt = eng.generate(prompt, n=n, temperature=0.0, seed=0, precision=prec)
            matches = sum(a == b for a, b in zip(ref_txt, got_txt))
            exact = (ref_txt == got_txt)
            print(f"  {label:35s} [{prec}]: exact={exact} ({matches}/{len(ref_txt)} chars), kernel={eng.last_kernel_ms:.3f} ms")
            if prec == "fp32":
                assert exact, f"FP32 greedy mismatch!\nREF: {ref_txt}\nGOT: {got_txt}"

    print("\n=== 5. Verify Temperature Sampling (never emits unknown token id=1, diverse seeds) ===")
    for prec in ("fp16", "fp16_tc", "ptx_b1", "ptx_tc"):
        outs = eng.generate_batch("~今夜的月", batch_size=256, n=200, temperature=0.85, seed=7, precision=prec, decode_text=False)
        n_unk = sum(1 for x in outs if x == 1)
        unique_seqs = len({tuple(outs[b * 200 : (b + 1) * 200]) for b in range(256)})
        print(f"  [{prec:7s}] 256 x 200 = 51,200 sampled tokens: unk_count={n_unk}, unique_seqs={unique_seqs}/256, kernel={eng.last_kernel_ms:.3f} ms")
        assert n_unk == 0, "Unknown token (id=1) was emitted!"
        assert unique_seqs == 256, "Expected 256 distinct sequences across seeds!"

    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
