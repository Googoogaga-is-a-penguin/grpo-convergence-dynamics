# Qwen3-0.6B two-token mirror experiment (head-only, corrected)

Shared prompt; two tokens from {A,B}; reward depends on the second token;
r0=(1,0), r1=(0,2); only the two output-head rows are trained; 400 steps, 100 seeds, eta=0.001.
p2A = p0[0]*p1[0][0] + p0[1]*p1[1][0] (correct marginal); z = p0-weighted logit difference at position 2.

| coupling | mode | seeds | mean p2A(final) | std p2A | mean z(final) | std z | 95% CI (z) |
|---|---|---:|---:|---:|---:|---:|---|
| coupled | perprompt | 100 | 0.3113 | 0.0000 | -0.8120 | 0.0000 | [-0.81, -0.81] |
| coupled | global | 100 | 0.0002 | 0.0002 | -8.7687 | 0.8653 | [-8.94, -8.60] |
| independent | perprompt | 100 | 0.4424 | 0.4947 | -1.1310 | 10.5249 | [-3.19, 0.93] |
| independent | global | 100 | 0.0001 | 0.0002 | -9.7668 | 1.3040 | [-10.02, -9.51] |

Expected: coupled per-prompt p2A and z constant (pathwise cancellation);
independent per-prompt z has mean near its initial value with non-zero fluctuation;
global-std moves p2A toward B and z negative.

