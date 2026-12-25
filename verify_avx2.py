"""Verify numerical parity of the AVX2+FMA3+F16C CPU engine against shipped daughter.py (float64)."""
import os
import sys
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "daughter-eim1")
sys.path.insert(0, MODEL_DIR)

from daughter import Daughter
from daughter_cpu import DaughterCPU


def greedy_reference(ref: Daughter, text: str, n: int) -> str:
    ids = ref.encode(text)
    window = []
    for i in ids[:-1]:
        window = ref._push(window, i)
    nxt = ids[-1]
    with torch.no_grad():
        for _ in range(n):
            window = ref._push(window, nxt)
            lp = ref.forward(torch.tensor([window]))[0, -1].clone()
            lp[1] = -torch.inf
            nxt = int(lp.argmax())
            ids.append(nxt)
    return ref.decode(ids)


def main():
    print("Loading reference Daughter (float64) and AVX2 CPU engine...")
    ref = Daughter.load(MODEL_DIR, dtype=torch.float64)
    cpu = DaughterCPU(MODEL_DIR)
    print(f"CPU engine loaded: vocab={cpu.vocab_size}, period={cpu.period}, threads={cpu.num_threads}")

    # 1. Vocab / encode / decode parity
    assert cpu.vocab == ref.vocab, "Vocab mismatch!"
    test_str = "~今夜的月光如水，花落知多少？UNKNOWN_XYZ\n"
    assert cpu.encode(test_str) == ref.encode(test_str), "Encode mismatch!"
    assert cpu.decode(cpu.encode(test_str)) == ref.decode(ref.encode(test_str)), "Decode mismatch!"
    print("[PASS] 1. Vocab / UTF-8 encode & decode exact match")

    # 2. forward() accuracy across B=8, T=128 (FP32 and FP16)
    torch.manual_seed(1234)
    ids_t = torch.randint(0, ref.c["vocab"], (8, 128))
    with torch.no_grad():
        lp_ref = ref.forward(ids_t)  # [8, 128, 384] float64

    for prec, max_abs_tol, max_kl_tol in [("fp32", 2e-5, 1e-6), ("fp16", 2.5e-2, 5e-5)]:
        arr, ms = cpu.forward_ids(ids_t.tolist(), precision=prec)
        lp_cpu = torch.frombuffer(bytearray(arr), dtype=torch.float32).reshape(8, 128, 384).to(torch.float64)
        abs_diff = (lp_cpu - lp_ref).abs()
        max_abs = float(abs_diff.max())
        mean_abs = float(abs_diff.mean())
        p_ref = lp_ref.exp()
        kl = (p_ref * (lp_ref - lp_cpu)).sum(dim=-1)
        max_kl = float(kl.max())
        mean_kl = float(kl.mean())
        top1 = float((lp_cpu.argmax(-1) == lp_ref.argmax(-1)).to(torch.float64).mean())
        print(
            f"[{'PASS' if max_abs < max_abs_tol and max_kl < max_kl_tol else 'FAIL'}] "
            f"2. forward({prec}, B=8, T=128) in {ms:.2f} ms | "
            f"max_abs={max_abs:.2e} mean_abs={mean_abs:.2e} | max_KL={max_kl:.2e} mean_KL={mean_kl:.2e} | top1={top1*100:.2f}%"
        )
        assert max_abs < max_abs_tol, f"forward({prec}) max_abs {max_abs} >= {max_abs_tol}"
        assert max_kl < max_kl_tol, f"forward({prec}) max_KL {max_kl} >= {max_kl_tol}"

    # 3. Greedy autoregressive generation parity: short (n=80), multi-reset (n=260), and long prompt (P=140 > 128)
    prompts_and_lens = [
        ("~今夜的月", 80),
        ("~", 260),
        ("~" + "今夜的月光如水，花落知多少。" * 10, 80),  # 141 chars > 128!
    ]
    for prompt, n_gen in prompts_and_lens:
        ref_out = greedy_reference(ref, prompt, n_gen)
        for prec in ("fp32", "fp16"):
            # Test B=1 single-core (1T), B=1 multi-core spin-barrier (4T & 6T), AND B=20 lockstep multi-threaded path!
            out_b1_1t = cpu.generate(prompt, n=n_gen, temperature=0.0, seed=0, precision=prec, num_threads=1)
            out_b1_4t = cpu.generate(prompt, n=n_gen, temperature=0.0, seed=0, precision=prec, num_threads=4)
            out_b1_auto = cpu.generate(prompt, n=n_gen, temperature=0.0, seed=0, precision=prec, num_threads=0)
            out_b20 = cpu.generate_batch(prompt, batch_size=20, n=n_gen, temperature=0.0, seed=0, precision=prec)
            matches_b1 = sum(a == b for a, b in zip(out_b1_1t, ref_out))
            mt_ok = (out_b1_4t == ref_out) and (out_b1_auto == ref_out)
            all_b20_match = all(s == ref_out for s in out_b20)
            ok = (out_b1_1t == ref_out) and mt_ok and all_b20_match
            print(
                f"[{'PASS' if ok else 'FAIL'}] 3. Greedy ({prec}, P={len(prompt)}, n={n_gen}): "
                f"1T={matches_b1}/{len(ref_out)}, MT(4T/6T)={mt_ok}, B=20={all_b20_match}"
            )
            assert ok, f"Greedy mismatch for {prec}, P={len(prompt)}, n={n_gen}!"

    # 4. Multi-threaded batched temperature sampling (B=96, n=200 -> tests 6x16 lockstep + 128->64 resets + RNG)
    for prec in ("fp16", "fp32"):
        outs = cpu.generate_batch("~今夜的月", batch_size=96, n=200, temperature=0.85, seed=42, precision=prec)
        unk_count = sum(s.count(cpu.vocab[1]) for s in outs)
        unique_count = len(set(outs))
        assert unk_count == 0, f"Found {unk_count} unknown tokens in {prec}!"
        assert unique_count == 96, f"Expected 96 unique sequences, got {unique_count}!"
        print(
            f"[PASS] 4. Batched sampling ({prec}, B=96, n=200): "
            f"0 unk tokens, {unique_count}/96 unique, {cpu.last_ms:.2f} ms ({96*200/(cpu.last_ms/1000):.0f} tok/s)"
        )

    print("\nALL AVX2 CPU ENGINE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
