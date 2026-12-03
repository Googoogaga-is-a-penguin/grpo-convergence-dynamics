# MLP scope experiment: shared vs context-dependent policy

Two contexts, mirror rewards r0=(0,1,2), r1=20-10*r0; G=8, eta=0.02, 1200 steps, 10 seeds.
Per-prompt population-std weights vs global-std weights. Shared policy: both contexts use
the same policy (the assumption of the cancellation theorems). Context-dependent: one-hot
context inputs, so the shared-policy assumption fails.

10 seeds per condition; entries are mean +/- std of J at the given step, and the mean of the last 100 steps.

| policy | weights | J(0) | J(400) | J(800) | J(1200) | mean last 100 |
|---|---|---:|---:|---:|---:|---:|
| shared | perprompt | 5.500 +/- 0.000 | 5.376 +/- 0.337 | 5.418 +/- 0.489 | 5.447 +/- 0.803 | 5.405 +/- 0.742 |
| shared | global | 5.500 +/- 0.000 | 9.987 +/- 0.002 | 9.993 +/- 0.002 | 9.996 +/- 0.002 | 9.995 +/- 0.002 |
| context-dependent | perprompt | 5.606 +/- 0.865 | 10.976 +/- 0.011 | 10.994 +/- 0.003 | 10.997 +/- 0.002 | 10.997 +/- 0.002 |
| context-dependent | global | 5.606 +/- 0.865 | 10.925 +/- 0.148 | 10.939 +/- 0.149 | 10.943 +/- 0.150 | 10.942 +/- 0.150 |

Expected: shared + per-prompt std stays near initialization (mirror cancellation);
shared + global std learns; context-dependent + per-prompt std learns (cancellation breaks).

