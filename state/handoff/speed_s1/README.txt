Kaggle SPEED benchmark, 2xT4, torch 2.11.0+cu130, 13.5 min, run 2026-12-17 by the human. Full JSON pasted in chat; key numbers:
p48 base 40,051 tok/s (micro 4, no compile); compile 67,285; combined (compile, auto SDPA, micro 4) 68,964 = r 0.60; peak 4.29 GB with compile.
sdpa_efficient 37,342 (slower than auto); sdpa_math 21,136; sdpa_flash/cudnn: no kernel on T4; loss_chunk2048 34,429; mb2 37,928; mb8 OOM (no compile); gpu1 19,748.
138M twin138_dense: micro 4 OOM (no compile); micro 2 15,974; micro 2 + compile 23,578 tok/s (peak 5.78 GB) -> r138 0.598 -> 3.0B tokens, 40.7 h charged (35.3 h training only).
Same last_loss across flags (10.72072 p48; 10.77155 138M): compile does not change the numbers at this precision.
Stage 3 campaign at 68,964: 21.0 h (17.3 train + 2.6 val + start-up), 2 sessions; 20 h line needs 73,146.
Untested: micro 4 / micro 8 WITH compile (compile cut memory 9.7 -> 4.3 GB, so they may now fit and be faster).
