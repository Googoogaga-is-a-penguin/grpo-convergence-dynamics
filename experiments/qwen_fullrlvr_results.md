# Qwen3-0.6B full-backprop RLVR mirror experiment

Full transformer policy-gradient update (not head-only). Shared prompt, two actions A/B,
mirror rewards r0=(1,0), r1=(0,2), G=8, SGD lr=1e-5, 20 steps, 2 seeds, delta=0.
p_A(t) is recorded BEFORE the update at step t (so p_A(19) is after 19 updates).

| coupling | mode | seed | p_A(0) | p_A(5) | p_A(10) | p_A(19) |
|---|---|---:|---:|---:|---:|---:|
| coupled | perprompt | 0 | 0.7668 | 0.7668 | 0.7668 | 0.7668 |
| coupled | perprompt | 1 | 0.7668 | 0.7668 | 0.7668 | 0.7668 |
| coupled | global | 0 | 0.7668 | 0.6903 | 0.6125 | 0.4344 |
| coupled | global | 1 | 0.7668 | 0.6838 | 0.5814 | 0.4076 |
| independent | perprompt | 0 | 0.7668 | 0.7666 | 0.7758 | 0.8174 |
| independent | perprompt | 1 | 0.7668 | 0.8336 | 0.7959 | 0.7451 |
| independent | global | 0 | 0.7668 | 0.7030 | 0.6029 | 0.4250 |
| independent | global | 1 | 0.7668 | 0.7408 | 0.6601 | 0.5486 |

Expected: coupled per-prompt p_A constant (pathwise cancellation, zero gradient);
global-std moves p_A toward B; independent per-prompt fluctuates with zero mean drift.

