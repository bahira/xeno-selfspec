# XENO self-speculative

Speculative decoding where the draft and the verifier are the **same** model at
different precision tiers: draft with TriStream T0 (or T0+T1), verify K+1 tokens
in one exact v7 GEMV pass.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Why it is interesting

No second model, no extra RAM: the draft is the low-precision view of the same
weights, and the verifier is the exact path. If the acceptance rate is high, the
exact pass checks several tokens at once.

## Measured (from the Linux 8-core run)

| Mode | Tokens vs raw | Latency |
|---|---|---:|
| Raw BF16 | reference | 8.91 ms/tok |
| v7 exact | 100% identical | 7.03 ms/tok (1.27x) |
| Draft T0 verify | 100% identical | 18.38 ms/tok (**0.48x**) |
| Draft T0+T1 verify | 100% identical | 18.26 ms/tok (**0.49x**) |

## Measured here (2C/4T Windows)

`xeno_system.c` trains a small softmax classifier, quantizes it to BF16 and
splits it into TriStream planes:

```
train_acc=97.7%  top-1 agreement vs exact: T0=68.8%  T1=100.0%  T2=100.0%
```

That is the acceptance a speculative decoder would see for K=1. It is **not** an
end-to-end speedup proof: the verify pass still costs a full exact forward.

Re-ran here (WSL Ubuntu, 2 cores, gcc 13.3) with
`gcc -O3 -march=native -ffp-contract=off -fopenmp -I <XENO-2765>/usecases/part3 xeno_system.c -lm`:
`train_acc=97.7% ... T0=68.8% T1=100.0% T2=100.0%` (identical to the line above),
and system B `[RoPE-KV+Prune T=32768]`: `KV ratio=73.39%`, `memcmp=OK`,
`Pruned=508/512 pages`, `FalsePruned=0`. `xeno_system.c` needs
`xeno_common.h` from the XENO-2765 tree, so it is not self-contained.

## Honest scope

- On CPU with random weights, speculative decoding is **slower** (0.48-0.49x).
  Only the v7 exact path wins (1.27x).
- A trained 6-layer model raised acceptance (T0 56.9%, T0+T1 82.1% on the
  external run) but stayed 0.54x / 0.32x on CPU.
- The idea needs a compute-rich device where verifying K tokens costs one pass,
  or a much higher acceptance rate.
- The classifier here is one layer, not a Transformer; the 100% for T1 is
  optimistic for a real LLM.

## Contents

- `unified4k_selfspec.c` - the original prototype (external reference source,
  transformer keeps the raw path, draft helpers not included)
- `xeno_system.c` - the trained-draft acceptance experiment that runs here

## License

MIT.
