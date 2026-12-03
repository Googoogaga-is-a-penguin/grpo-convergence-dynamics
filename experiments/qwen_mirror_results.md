# Qwen3-0.6B feature-head mirror experiment

Shared prompt, hidden state of Qwen3-0.6B, only the two output-head rows for ' A'/' B' trained.
Rewards r0=(1,0), r1=(0,2), balanced mixture, G=8, eta=0.001, 400 steps, 100 seeds, delta=0.

Coupled: the same G action samples are used for both reward contexts (the construction of
Theorem 8.8); the per-prompt weighted advantages cancel pathwise, so the logit difference zdiff is exactly constant.
Independent: each context samples its own G actions; the per-prompt drift has zero mean but
non-zero pathwise fluctuations, so zdiff should random-walk around its initial value (mean drift zero).

| coupling | mode | seeds | mean z(final) | std z(final) | 95% CI (z) | mean z last-100 | mean p_A(final) |
|---|---|---:|---:|---:|---|---:|---:|
| coupled | perprompt | 100 | 1.1821 | 0.0000 | [1.18, 1.18] | 1.1821 | 0.7653 |
| coupled | global | 100 | -9.1500 | 1.0921 | [-9.36, -8.94] | -9.0256 | 0.0002 |
| independent | perprompt | 100 | 2.8057 | 11.0353 | [0.64, 4.97] | 2.9788 | 0.6301 |
| independent | global | 100 | -10.0206 | 3.2995 | [-10.67, -9.37] | -9.8187 | 0.0201 |

Expected: coupled per-prompt is exactly constant; independent per-prompt has mean near the
initial value with non-zero seed-to-seed fluctuation; global std moves p_A toward B.

