# Defect law and finite-step lower bound: exact verification

## 1. Exact finite-G formula: E[g] = (mu0 - mu1) E[s_X] (delta=0, std)

| G | p | mu0 | E[g] exact | (mu0-mu1)E[s] | diff |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.3 | 0.4 | -0.042000000000 | -0.042000000000 | -6.94e-18 |
| 2 | 0.3 | 0.5 | +0.000000000000 | +0.000000000000 | +0.00e+00 |
| 2 | 0.3 | 0.6 | +0.042000000000 | +0.042000000000 | +6.94e-18 |
| 2 | 0.5 | 0.4 | -0.050000000000 | -0.050000000000 | +0.00e+00 |
| 2 | 0.5 | 0.5 | +0.000000000000 | +0.000000000000 | +0.00e+00 |
| 2 | 0.5 | 0.6 | +0.050000000000 | +0.050000000000 | +0.00e+00 |
| 2 | 0.7 | 0.4 | -0.042000000000 | -0.042000000000 | +1.39e-17 |
| 2 | 0.7 | 0.5 | +0.000000000000 | +0.000000000000 | +0.00e+00 |
| 2 | 0.7 | 0.6 | +0.042000000000 | +0.042000000000 | -1.39e-17 |
| 3 | 0.3 | 0.4 | -0.059396969620 | -0.059396969620 | -4.86e-17 |
| 3 | 0.3 | 0.5 | -0.000000000000 | +0.000000000000 | -2.78e-17 |
| 3 | 0.3 | 0.6 | +0.059396969620 | +0.059396969620 | -3.47e-17 |
| 3 | 0.5 | 0.4 | -0.070710678119 | -0.070710678119 | -6.94e-17 |
| 3 | 0.5 | 0.5 | -0.000000000000 | +0.000000000000 | -5.55e-17 |
| 3 | 0.5 | 0.6 | +0.070710678119 | +0.070710678119 | -4.16e-17 |
| 3 | 0.7 | 0.4 | -0.059396969620 | -0.059396969620 | -1.39e-17 |
| 3 | 0.7 | 0.5 | +0.000000000000 | +0.000000000000 | +0.00e+00 |
| 3 | 0.7 | 0.6 | +0.059396969620 | +0.059396969620 | +1.39e-17 |
| 5 | 0.3 | 0.4 | -0.074288999063 | -0.074288999063 | -1.39e-17 |
| 5 | 0.3 | 0.5 | +0.000000000000 | +0.000000000000 | +0.00e+00 |
| 5 | 0.3 | 0.6 | +0.074288999063 | +0.074288999063 | +1.39e-17 |
| 5 | 0.5 | 0.4 | -0.086237243570 | -0.086237243570 | -2.78e-17 |
| 5 | 0.5 | 0.5 | -0.000000000000 | +0.000000000000 | -5.55e-17 |
| 5 | 0.5 | 0.6 | +0.086237243570 | +0.086237243570 | -8.33e-17 |
| 5 | 0.7 | 0.4 | -0.074288999063 | -0.074288999063 | -2.78e-17 |
| 5 | 0.7 | 0.5 | +0.000000000000 | +0.000000000000 | +0.00e+00 |
| 5 | 0.7 | 0.6 | +0.074288999063 | +0.074288999063 | +2.78e-17 |

## 2. Defect law: w_q = sigma_q^(-alpha), kappa = (1-1/G) D / B

| p | alpha | drift exact | kappa * grad J | D |
|---:|---:|---:|---:|---:|
| 0.3 | 0.0 | -8.268750e-01 | -8.268750e-01 | -2.062e+00 |
| 0.3 | 0.5 | -2.934634e-01 | -2.934634e-01 | -7.319e-01 |
| 0.3 | 1.0 | +0.000000e+00 | -2.225860e-17 | -5.551e-17 |
| 0.3 | 1.5 | +2.025090e-01 | +2.025090e-01 | +5.050e-01 |
| 0.3 | 2.0 | +3.937500e-01 | +3.937500e-01 | +9.820e-01 |
| 0.5 | 0.0 | -9.843750e-01 | -9.843750e-01 | -2.250e+00 |
| 0.5 | 0.5 | -3.344603e-01 | -3.344603e-01 | -7.645e-01 |
| 0.5 | 1.0 | +0.000000e+00 | +0.000000e+00 | +0.000e+00 |
| 0.5 | 1.5 | +2.115312e-01 | +2.115312e-01 | +4.835e-01 |
| 0.5 | 2.0 | +3.937500e-01 | +3.937500e-01 | +9.000e-01 |
| 0.7 | 0.0 | -8.268750e-01 | -8.268750e-01 | -2.062e+00 |
| 0.7 | 0.5 | -2.934634e-01 | -2.934634e-01 | -7.319e-01 |
| 0.7 | 1.0 | +0.000000e+00 | +2.225860e-17 | +5.551e-17 |
| 0.7 | 1.5 | +2.025090e-01 | +2.025090e-01 | +5.050e-01 |
| 0.7 | 2.0 | +3.937500e-01 | +3.937500e-01 | +9.820e-01 |

## 3. Independent pilot does not fix cancellation (delta=0, std, balanced)

| pilot M | G | p | drift |
|---:|---:|---:|---:|
| 2 | 2 | 0.5 | +0.000e+00 |
| 2 | 4 | 0.5 | +0.000e+00 |
| 4 | 2 | 0.5 | +1.388e-17 |
| 4 | 4 | 0.5 | +0.000e+00 |
| 6 | 2 | 0.5 | +1.943e-16 |
| 6 | 4 | 0.5 | +2.776e-16 |

## 4. Smoothing scalings (G=6, p=0.5, balanced)

| smoothing | delta | drift | log-slope |
|---|---:|---:|---:|
| additive 1/(s+delta) | 1e-01 | -3.500829e-02 |  |
| additive 1/(s+delta) | 1e-02 | -4.256613e-03 | 0.915 |
| additive 1/(s+delta) | 1e-03 | -4.348892e-04 | 0.991 |
| additive 1/(s+delta) | 1e-04 | -4.358325e-05 | 0.999 |
| quadratic 1/sqrt(s^2+delta^2) | 1e-01 | -5.062844e-03 |  |
| quadratic 1/sqrt(s^2+delta^2) | 1e-02 | -5.251163e-05 | 1.984 |
| quadratic 1/sqrt(s^2+delta^2) | 1e-03 | -5.253129e-07 | 2.000 |
| quadratic 1/sqrt(s^2+delta^2) | 1e-04 | -5.253148e-09 | 2.000 |

## 5. Imbalance: drift linear in mu0 - mu1 (G=6, p=0.5, delta=0)

| mu0 | drift | (mu0-mu1)E[s] |
|---:|---:|---:|---:|:---:|
| 0.40 | -0.089420 | -0.089420 |
| 0.45 | -0.044710 | -0.044710 |
| 0.50 | +0.000000 | +0.000000 |
| 0.55 | +0.044710 | +0.044710 |
| 0.60 | +0.089420 | +0.089420 |

## 6. Population finite-step budget: steps from p=0.5 to p=0.4 (additive)

| delta | H = sum eta | relative to previous | two-sided [0.879/d, 3.442/d] (G=8) | inside |
|---:|---:|---:|---:|:---:|
| 1e-02 | 105.3 |  | [87.89, 344.2] | yes |
| 1e-03 | 1032 | 9.8x | [878.9, 3442] | yes |
| 1e-04 | 1.03e+04 | 10.0x | [8789, 3.442e+04] | yes |

### G=3 check (acceptance counterexample: delta=0.4)

| G | delta | H | two-sided bound | inside |
|---:|---:|---:|---:|:---:|
| 3 | 0.4 | 6.5919 | [2.8837, 11.2950] | yes |
| 3 | 0.1 | 16.5641 | [11.5350, 45.1800] | yes |

### Population large-step check (eta=20, delta=0.4, G=3)

eta0=0.3846/((1-1/G)delta)=1.4422; eta=20; condition met=False
H=20.0000; continuous upper=11.2950; discrete upper=16.9312; lower=2.8837

## 7. kappa_q debiasing with an independent pilot recovers the true gradient

Pilot size M; weight w_q = 1/s_pilot; divide by kappa_hat_q = (1-1/G)/s_pilot.
Conditional on a non-degenerate pilot, the drift is grad J_q exactly (for any M).

| M | G | p | debiased drift | true grad J (mu0=0.5) | max diff |
|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 0.3 | -0.945000000 | -0.945000000 | +0.00e+00 |
| 2 | 2 | 0.5 | -1.125000000 | -1.125000000 | +0.00e+00 |
| 2 | 2 | 0.7 | -0.945000000 | -0.945000000 | +0.00e+00 |
| 2 | 4 | 0.3 | -0.945000000 | -0.945000000 | +0.00e+00 |
| 2 | 4 | 0.5 | -1.125000000 | -1.125000000 | +0.00e+00 |
| 2 | 4 | 0.7 | -0.945000000 | -0.945000000 | +0.00e+00 |
| 4 | 2 | 0.3 | -0.945000000 | -0.945000000 | +1.11e-16 |
| 4 | 2 | 0.5 | -1.125000000 | -1.125000000 | +0.00e+00 |
| 4 | 2 | 0.7 | -0.945000000 | -0.945000000 | +1.11e-16 |
| 4 | 4 | 0.3 | -0.945000000 | -0.945000000 | +1.11e-16 |
| 4 | 4 | 0.5 | -1.125000000 | -1.125000000 | +0.00e+00 |
| 4 | 4 | 0.7 | -0.945000000 | -0.945000000 | +1.11e-16 |

## 8. Theoretical lower-bound constants (c=10, p in [1/4,3/4])

| smoothing | |D| upper bound | H lower bound to reduce gap by 0.1 |
|---|---:|---:|
| additive | |D| <= 1.04 delta | H >= 1.71*Delta/delta (Delta=0.1: 0.171/delta) |
| quadratic | |D| <= 27.7 delta^2 | H >= 0.064*Delta/delta^2 (Delta=0.1: 0.0064/delta^2) |

## 9. General action set: 3-action mirror pair, softmax policy

r0=(1,0,0.5), r1=c(1-r0), c=7, theta=(0.3,-0.2,0.1), G=5.

grad1 + c*grad0 max error: 5.55e-17
defect law (balanced) max error: 1.39e-17
defect law mu0=0.3: max error 8.33e-17
defect law mu0=0.5: max error 1.39e-17
defect law mu0=0.7: max error 1.04e-17
per-prompt std drift max: 5.55e-18

## 10. Critical exponent for unbalanced mixture

mu0=0.6, mu1=0.4, c=10; alpha* = 1 - ln(mu0/mu1)/ln(c).

alpha* = 0.823909

| alpha | D (population) | drift |
|---:|---:|---:|---:|:---:|
| 0.500000 | -4.701631e-01 | -4.701631e-01 |
| 0.800000 | -2.956153e-02 | -2.956153e-02 |
| 0.823909 | +1.110223e-16 | +1.110223e-16 |
| 1.000000 | +2.000000e-01 | +2.000000e-01 |
| 1.200000 | +3.993071e-01 | +3.993071e-01 |

Sign flip for unbalanced mixture: mu0=0.99, mu1=0.01, c=10.

alpha* = -0.995635

| alpha | D | B | sign(kappa) |
|---:|---:|---:|---:|
| -1.20 | -0.129471 | +0.445000 | - |
| -0.50 | +0.238214 | +0.445000 | + |
| 0.50 | +0.677675 | +0.445000 | + |
| 1.00 | +0.980000 | +0.445000 | + |

## 11. Stochastic finite-step lower bound: direct simulation

exact logit update theta += eta*g; c=10, G=8, p0=0.5, delta=0.1, eta=1e-3, N=500, 100 seeds.
Independent (population) weights, not sample std; this checks the 27/32 instance of Theorem 4.4.

|D| = 0.073529, gap0 = 2.2500, theorem 4.4 bound (27/32) = 2.218980
empirical E[gap] = 2.231946 +/- 0.000130
bound holds: True

## 12. Stochastic bound for the sample std (quadratic smoothing)

exact logit update theta += eta*g; c=10, G=8, p0=0.5, delta=0.1, eta=1e-3, N=1000, 100 seeds.
Sample std w=1/sqrt(s^2+delta^2); C_D=0.54, eps=1/2 -> coefficient 0.88875.

|D| = 0.009610, coefficient = 0.88875, bound = 2.241459
empirical E[gap] = 2.244276 +/- 0.000154
bound holds: True

## 13. Exact finite-G sample-std law and two-sided budget (additive smoothing)

Balanced mirror pair, full-group 1/G std, w=1/(s_X+delta) (TRL std+eps).
Exact: E[g] = -(1/2)(c-1) delta E[s_X^2/((s_X+delta)(c s_X+delta))].

| G | p | delta | exact E[g] | MC mean | MC s.e. | |diff|/s.e. | consistent |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 0.3 | 0.01 | -1.849243e-03 | -1.967445e-03 | 1.22e-04 | 0.97 | yes |
| 2 | 0.3 | 0.1 | -1.544118e-02 | -1.555501e-02 | 1.12e-04 | 1.01 | yes |
| 2 | 0.5 | 0.01 | -2.201479e-03 | -2.352819e-03 | 1.24e-04 | 1.22 | yes |
| 2 | 0.5 | 0.1 | -1.838235e-02 | -1.852195e-02 | 1.14e-04 | 1.23 | yes |
| 2 | 0.7 | 0.01 | -1.849243e-03 | -1.967445e-03 | 1.22e-04 | 0.97 | yes |
| 2 | 0.7 | 0.1 | -1.544118e-02 | -1.555501e-02 | 1.12e-04 | 1.01 | yes |
| 4 | 0.3 | 0.01 | -3.302997e-03 | -3.292383e-03 | 9.84e-05 | 0.11 | yes |
| 4 | 0.3 | 0.1 | -2.713668e-02 | -2.712995e-02 | 9.01e-05 | 0.07 | yes |
| 4 | 0.5 | 0.01 | -3.845254e-03 | -3.906878e-03 | 7.69e-05 | 0.80 | yes |
| 4 | 0.5 | 0.1 | -3.165288e-02 | -3.171380e-02 | 7.06e-05 | 0.86 | yes |
| 4 | 0.7 | 0.01 | -3.302997e-03 | -3.292383e-03 | 9.84e-05 | 0.11 | yes |
| 4 | 0.7 | 0.1 | -2.713668e-02 | -2.712995e-02 | 9.01e-05 | 0.07 | yes |
| 8 | 0.3 | 0.01 | -4.133828e-03 | -4.107731e-03 | 5.83e-05 | 0.45 | yes |
| 8 | 0.3 | 0.1 | -3.361760e-02 | -3.359406e-02 | 5.42e-05 | 0.43 | yes |
| 8 | 0.5 | 0.01 | -4.360975e-03 | -4.435317e-03 | 2.95e-05 | 2.52 | yes |
| 8 | 0.5 | 0.1 | -3.595225e-02 | -3.602357e-02 | 2.80e-05 | 2.54 | yes |
| 8 | 0.7 | 0.01 | -4.133828e-03 | -4.107731e-03 | 5.83e-05 | 0.45 | yes |
| 8 | 0.7 | 0.1 | -3.361760e-02 | -3.359406e-02 | 5.42e-05 | 0.43 | yes |

### Direct enumeration check (advantage formula, not the closed form)

| G | p | delta | direct enumeration | closed form | diff |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.2 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 2 | 0.2 | 0.05 | -6.48064806e-03 | -6.48064806e-03 | 1.0e-17 |
| 2 | 0.2 | 0.3 | -2.54716981e-02 | -2.54716981e-02 | 0.0e+00 |
| 2 | 0.5 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 2 | 0.5 | 0.05 | -1.01260126e-02 | -1.01260126e-02 | 3.5e-18 |
| 2 | 0.5 | 0.3 | -3.97995283e-02 | -3.97995283e-02 | 6.9e-18 |
| 2 | 0.8 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 2 | 0.8 | 0.05 | -6.48064806e-03 | -6.48064806e-03 | 6.1e-18 |
| 2 | 0.8 | 0.3 | -2.54716981e-02 | -2.54716981e-02 | 3.5e-18 |
| 3 | 0.2 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 3 | 0.2 | 0.05 | -9.66185633e-03 | -9.66185633e-03 | 8.7e-18 |
| 3 | 0.2 | 0.3 | -3.72299169e-02 | -3.72299169e-02 | 0.0e+00 |
| 3 | 0.5 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 3 | 0.5 | 0.05 | -1.50966505e-02 | -1.50966505e-02 | 3.5e-18 |
| 3 | 0.5 | 0.3 | -5.81717452e-02 | -5.81717452e-02 | 1.4e-17 |
| 3 | 0.8 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 3 | 0.8 | 0.05 | -9.66185633e-03 | -9.66185633e-03 | 0.0e+00 |
| 3 | 0.8 | 0.3 | -3.72299169e-02 | -3.72299169e-02 | 6.9e-18 |
| 5 | 0.2 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 5 | 0.2 | 0.05 | -1.33910453e-02 | -1.33910453e-02 | 1.7e-17 |
| 5 | 0.2 | 0.3 | -5.00499112e-02 | -5.00499112e-02 | 1.1e-16 |
| 5 | 0.5 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 5 | 0.5 | 0.05 | -1.88040929e-02 | -1.88040929e-02 | 7.6e-17 |
| 5 | 0.5 | 0.3 | -7.17353554e-02 | -7.17353554e-02 | 1.1e-16 |
| 5 | 0.8 | 0 | +0.00000000e+00 | -0.00000000e+00 | 0.0e+00 |
| 5 | 0.8 | 0.05 | -1.33910453e-02 | -1.33910453e-02 | 4.7e-17 |
| 5 | 0.8 | 0.3 | -5.00499112e-02 | -5.00499112e-02 | 1.4e-17 |

### Two-sided budget for the actual sample-std algorithm

H in [8*Delta*c/(4.5*(c-1)*delta), 2*Delta*Bmax/(4.5*(3/16)^2*(c-1)*delta*(1-1/G))],
Bmax=(1/2+smin)(c/2+smin), c=10, Delta=0.45, smin=sqrt(3)/4.

| G | delta | H | H*delta | window (H*delta) | inside |
|---:|---:|---:|---:|---|---:|
| 3 | 0.01 | 124.6450 | 1.2465 | [0.889, 4.806] | yes |
| 3 | 0.001 | 1220.8160 | 1.2208 | [0.889, 4.806] | yes |
| 3 | 0.0001 | 12182.5730 | 1.2183 | [0.889, 4.806] | yes |
| 8 | 0.01 | 93.2870 | 0.9329 | [0.889, 3.662] | yes |
| 8 | 0.001 | 913.1910 | 0.9132 | [0.889, 3.662] | yes |
| 8 | 0.0001 | 9112.2640 | 0.9112 | [0.889, 3.662] | yes |

## 14. Quadratic smoothing sample std: strict two-sided bound

Balanced mirror pair, w=1/sqrt(s_X^2+delta^2). Exact E[g]=(1/2)E[f],
f=-delta^2(c^2-1)s^2/[A B(B+cA)], A=sqrt(s^2+delta^2), B=sqrt(c^2 s^2+delta^2).
H computed by Simpson integration of 1/(p(1-p)|E[g]|) from p=0.4 to 0.5.

| G | delta | H | H*delta^2 | window (H*delta^2) | inside |
|---:|---:|---:|---:|---|---:|
| 3 | 0.01 | 10442.7943 | 1.0443 | [0.7619, 26.6060] | yes |
| 3 | 0.001 | 1043927.1553 | 1.0439 | [0.7619, 26.6060] | yes |
| 3 | 0.0001 | 104392363.3144 | 1.0439 | [0.7619, 26.6060] | yes |
| 8 | 0.01 | 7611.3563 | 0.7611 | [0.5345, 33.7902] | yes |
| 8 | 0.001 | 760851.8732 | 0.7609 | [0.5345, 33.7902] | yes |
| 8 | 0.0001 | 76084903.6124 | 0.7608 | [0.5345, 33.7902] | yes |

## 15. K=3 anti-learning certificate (exact rationals)

pi=(131,752,117)/1000, r0=(87,875,981)/1000, G=2, mirror r1=A-c r0.
E[<gradJ,g>] is summed over ordered pairs (a,b), a!=b, with exact Fractions.

C = -12181977552105391/388927250000000000 = -0.031321995

| c | delta | exact E[<gradJ,g>] | decimal | sign |
|---:|---:|---|---:|:---:|
| 2 | 1/100 | -938216271599628939881/48281071288800000000000000 | -1.943238e-05 | NEG |
| 2 | 1/1000 | -393175983390779651623/106966777612800000000000000 | -3.675683e-06 | NEG |
| 2 | 1/10000 | -3024007958028184309240195253/7772234987140185216900000000000000 | -3.890783e-07 | NEG |
| 10 | 1/100 | -3209188433359994532417/8167942720000000000000000 | -3.929005e-04 | NEG |
| 10 | 1/1000 | -1591885531622429926690413/26280897110720000000000000000 | -6.057196e-05 | NEG |
| 10 | 1/10000 | -21964445090933478397966541907/3478894034179309363100000000000000 | -6.313629e-06 | NEG |

### Large-step check: the upper bound needs the step condition

eta0(delta)=0.444/delta=1.1100; eta=16.0; condition met=False
H=16.0000; lower bound 0.889/delta=2.2225; continuous upper 3.204/((1-1/G)delta)=12.0150; discrete upper 4.806/((1-1/G)delta)=18.0225
The continuous upper bound is not claimed when eta > eta0; the lower bound still holds.

## 16. Conditional K=3 positive example (exact rationals)

pi=(1,1,1)/3, r0=(0,1,2), G=2, mirror r1=A-c r0.
C=sum pi_a pi_b (grad_a-grad_b)/(r_a-r_b) = 2/9 > 0.

C = 2/9 = 0.222222222

| c | delta | exact E[<gradJ,g>] | decimal | sign |
|---:|---:|---|---:|:---:|
| 2 | 1/100 | 25/92259 | +2.709763e-04 | POS |
| 2 | 1/1000 | 250/9022509 | +2.770848e-05 | POS |
| 2 | 1/10000 | 2500/900225009 | +2.777083e-06 | POS |
| 10 | 1/100 | 3805075/861077217 | +4.418971e-03 | POS |
| 10 | 1/1000 | 3755500750/8360857672167 | +4.491765e-04 | POS |
| 10 | 1/10000 | 3750550007500/83360835766721667 | +4.499175e-05 | POS |

## 17. Explicit finite-delta two-sided bounds for K=3 (Theorem 8.5h)

For each ordered pair q_ab=(g_a-g_b)/(r_a-r_b), C=sum pi_a pi_b q_ab, C+=sum_{q>0} pi pi q, C-=sum_{q<0} pi pi (-q).
s_min=min |r_a-r_b|/2, A=(c-1)^2/(4c), L(delta)=c s_min^2/(c s_min^2+(c+1)s_min delta+delta^2).
Theorem 8.5h: A delta [C-(1-L)C+] <= E[<gradJ,g>] <= A delta [C+(1-L)C-] for EVERY delta>0.

### positive: pi uniform, r0=(0,1,2)

C=2/9 (+0.222222222), C+=0.222222222, C-=0.000000000, s_min=1/2 (0.5000)

| c | delta | exact E | lower | upper | inside |
|---:|---:|---:|---:|---:|:---:|
| 2 | 1/100 | +2.709763e-04 | +2.696348e-04 | +2.777778e-04 | yes |
| 2 | 1/1000 | +2.770848e-05 | +2.769464e-05 | +2.777778e-05 | yes |
| 2 | 1/10000 | +2.777083e-06 | +2.776945e-06 | +2.777778e-06 | yes |
| 2 | 1/2 | +5.555556e-03 | +4.629630e-03 | +1.388889e-02 | yes |
| 10 | 1/100 | +4.418971e-03 | +4.402959e-03 | +4.500000e-03 | yes |
| 10 | 1/1000 | +4.491765e-04 | +4.490120e-04 | +4.500000e-04 | yes |
| 10 | 1/10000 | +4.499175e-05 | +4.499010e-05 | +4.500000e-05 | yes |
| 10 | 1/2 | +1.158009e-01 | +1.022727e-01 | +2.250000e-01 | yes |

### counterexample: Theorem 8.5f parameters

C=-12181977552105391/388927250000000000 (-0.031321995), C+=0.043833788, C-=0.075155783, s_min=53/1000 (0.0530)

| c | delta | exact E | lower | upper | inside |
|---:|---:|---:|---:|---:|:---:|
| 2 | 1/100 | -1.943238e-05 | -5.182339e-05 | -1.742745e-05 | yes |
| 2 | 1/1000 | -3.675683e-06 | -4.066976e-06 | -3.655105e-06 | yes |
| 2 | 1/10000 | -3.890783e-07 | -3.930723e-07 | -3.888720e-07 | yes |
| 2 | 53/1000 | +7.433641e-05 | -4.011074e-04 | +1.244298e-04 | yes |
| 10 | 1/100 | -3.929005e-04 | -7.889932e-04 | -3.689884e-04 | yes |
| 10 | 1/1000 | -6.057196e-05 | -6.523487e-05 | -6.032740e-05 | yes |
| 10 | 1/10000 | -6.313629e-06 | -6.361092e-06 | -6.311177e-06 | yes |
| 10 | 53/1000 | +4.310197e-04 | -5.927703e-03 | +1.038055e-03 | yes |

### Explicit anti-learning interval (counterexample)

|C|/C- = 0.416761; C+(1-L)C- < 0  <=>  L > 1-|C|/C- = 0.583239

c=2: delta* = 0.022160 (L(delta*)=target); for 0<delta<delta*, upper bound < 0
  delta=1/100: E=-1.943238e-05, upper=-1.742745e-05, upper<0=True, inside=True
  delta=1/1000: E=-3.675683e-06, upper=-3.655105e-06, upper<0=True, inside=True
  delta=1/10000: E=-3.890783e-07, upper=-3.888720e-07, upper<0=True, inside=True
  claimed boundary delta=221/10000: E=-9.615923e-06, upper=-1.523526e-07, upper<0=True, inside=True
c=10: delta* = 0.032605 (L(delta*)=target); for 0<delta<delta*, upper bound < 0
  delta=1/100: E=-3.929005e-04, upper=-3.689884e-04, upper<0=True, inside=True
  delta=1/1000: E=-6.057196e-05, upper=-6.032740e-05, upper<0=True, inside=True
  delta=1/10000: E=-6.313629e-06, upper=-6.311177e-06, upper<0=True, inside=True
  claimed boundary delta=163/5000: E=-2.408717e-04, upper=-2.108931e-07, upper<0=True, inside=True

### Explicit positive budget (c=10, pi uniform, r0=(0,1,2))

delta=1/10: L=0.816993, A*C*L=0.367647, H<=Delta/(A C L delta)=12.240000 = 1.2240/delta
delta=1/100: L=0.978435, A*C*L=0.440296, H<=Delta/(A C L delta)=102.204000 = 1.0220/delta
delta=1/1000: L=0.997804, A*C*L=0.449012, H<=Delta/(A C L delta)=1002.200400 = 1.0022/delta

### Random exact stress test of the two-sided inequality

197 random exact cases (3 actions, random pi/r/c/delta): violations = 0

Total two-sided inequality violations (deterministic table + stress test): 0

## 18. Global-trajectory budget fails; only instantaneous/local budget is claimed (Note 8.5h'')

Continuous-time logit flow dtheta/deta=E[g], r0=(0,1,2), c=10, delta=1e-2, start pi uniform.
Pooled gap reduction Delta corresponds to J0 = 1 - 2*Delta/(c-1); the nominal bound uses the
initial-pi rate A*C*L(delta)*delta = 0.45*L*delta. It is NOT a global trajectory bound.

L(delta) at pi uniform = 0.978435; A*C*L*delta = 0.004403

| Delta | actual H (RK4, dt=1e-3) | nominal Delta/(0.45 L delta) | ratio |
|---:|---:|---:|---:|
| 0.45 | 101.728 | 102.204 | 0.9953 |
| 1.0 | 225.883 | 227.120 | 0.9946 |
| 2.0 | 466.299 | 454.240 | 1.0265 |
| 3.0 | 814.487 | 681.360 | 1.1954 |

Ratios > 1 for Delta=2,3 confirm that the initial-rate bound is not a global trajectory budget; the first two rows show it happens to hold for small Delta. Hence Theorems 8.5g/8.5h only claim the instantaneous rate and local budgets.

## 19. Ordering cancellation (K=2) and sharp safety phase diagram (K>=3)

### Ordering cancellation: opposite action orderings cancel exactly (sample std, delta=0)

For a two-action bandit with shared policy p, per-prompt sample std (delta=0), balanced mixture.
If the two prompts rank the two actions oppositely, the pooled drift is exactly zero for any G.

| p | r0 | r1 | G | ||E[g]|| |
|---:|---|---|---:|---:|
| 0.5 | [1.0, 0.0] | [0.0, 10.0] | 2 | 0.000e+00 |
| 0.5 | [1.0, 0.0] | [0.0, 10.0] | 3 | 3.925e-17 |
| 0.5 | [1.0, 0.0] | [0.0, 10.0] | 4 | 0.000e+00 |
| 0.5 | [1.0, 0.0] | [0.0, 10.0] | 8 | 0.000e+00 |
| 0.3 | [2.0, -1.0] | [-3.0, 0.0] | 2 | 0.000e+00 |
| 0.3 | [2.0, -1.0] | [-3.0, 0.0] | 3 | 0.000e+00 |
| 0.3 | [2.0, -1.0] | [-3.0, 0.0] | 4 | 0.000e+00 |
| 0.3 | [2.0, -1.0] | [-3.0, 0.0] | 8 | 0.000e+00 |
| 0.7 | [0.5, 1.5] | [2.0, -1.0] | 2 | 0.000e+00 |
| 0.7 | [0.5, 1.5] | [2.0, -1.0] | 3 | 0.000e+00 |
| 0.7 | [0.5, 1.5] | [2.0, -1.0] | 4 | 0.000e+00 |
| 0.7 | [0.5, 1.5] | [2.0, -1.0] | 8 | 0.000e+00 |
| 0.5 | [100.0, 0.0] | [0.0, 0.01] | 2 | 0.000e+00 |
| 0.5 | [100.0, 0.0] | [0.0, 0.01] | 3 | 1.178e-16 |
| 0.5 | [100.0, 0.0] | [0.0, 0.01] | 4 | 0.000e+00 |
| 0.5 | [100.0, 0.0] | [0.0, 0.01] | 8 | 0.000e+00 |

Sharpness: same-ordering pair should give a nonzero drift.
same-order G=2: ||E[g]||=3.536e-01 (should be > 0)
same-order G=8: ||E[g]||=6.561e-01 (should be > 0)

### General K: negative affine reward pair cancels exactly (sample std, delta=0)

r1 = alpha*r0 + beta with alpha<0, any K, any G; per-prompt std, balanced mixture.

| K | G | max ||E[g]|| over 5 random negative-affine pairs |
|---:|---:|---:|---:|---:|
| 3 | 2 | 4.719e-17 |
| 3 | 3 | 1.993e-17 |
| 4 | 2 | 1.970e-17 |
| 4 | 3 | 3.987e-16 |

### Sharpness: a nonlinear order reversal does NOT cancel for K=3

pi uniform, r0=(0,1,2). Negative affine r1=-2*r0+5 cancels; nonlinear reversal r1=(0,-1,-8) does not.
This confirms that for K>2 the negative-affine family is codimension K-2, not an open cone.

negative affine -2*r0+5, sample std G=2: ||E[g]||=0.0000e+00
negative affine -2*r0+5, sample std G=3: ||E[g]||=6.0591e-17
nonlinear reversal (0,-1,-8), sample std G=2: ||E[g]||=0.0000e+00
nonlinear reversal (0,-1,-8), sample std G=3: ||E[g]||=2.6032e-02
nonlinear reversal (0,-1,-8), population std drift (G=2, factor 1-1/G=1/2): ||E[g]||=5.8572e-02
(For K=3, G=2 sample std any order reversal cancels because the drift depends only on the ordering sign;
 the nonlinear counterexample appears for population std or G>=3 sample std.)

### c-selection matters when pi has ties: pi=(1/2,1/4,1/4)

The proof requires c such that the remaining pi values are not all equal. c=0 fails; c=1 works.

| c | r(t) | t=100 | t=10^6 | sign as t->inf |
|---:|---|---:|---:|:---:|
| 0 | see code | +0.218750 | +0.218750 | positive |
| 1 | see code | -6.031289 | -62499.781250 | negative |

### Sharp safety phase diagram: uniform C=(K-1)/K^2; every non-uniform pi has C<0

| K | r | C | (K-1)/K^2 | match |
|---:|---|---:|---:|:---:|
| 3 | ['0', '1', '2'] | 2/9 | 2/9 | yes |
| 4 | ['0', '1', '2', '3'] | 3/16 | 3/16 | yes |
| 5 | ['0', '1', '2', '3', '4'] | 4/25 | 4/25 | yes |
| 7 | ['0', '1', '2', '3', '4', '5', '6'] | 6/49 | 6/49 | yes |

Non-uniform pi: choose c so the other two pi differ; set r=(0,1,t) with the sign of t making C<0.

| pi | r | C | sign |
|---|---|---:|:---:|
| ['1/2', '3/10', '1/5'] | ['0', '1', '-1000000'] | -5999912799912800009/500000500000000 | NEG |
| ['1/5', '1/2', '3/10'] | ['0', '1', '1000000'] | -2999961933371399999/166666500000000 | NEG |
| ['3/5', '7/20', '1/20'] | ['0', '1', '-1000000'] | -104996291496291500231/20000020000000000 | NEG |

K=4,5: one reward at -1e6, the others at 0,1,2,...

K=4: C=-1187477437398062430062509/156250625000468750000 (-7.599825e+03), sign=NEG
K=5: C=-2843674921163279531139644562599/625005000011875007500000000 (-4.549843e+03), sign=NEG

## 20. Quantitative fragility: distance to the negative affine orbit (Theorem 8.5l)

Two prompts, balanced mixture, population std. u_q=Pi r_q, sigma_q=||u_q||_pi, F_q=u_q/sigma_q.
Decompose u1=alpha*u0+v with v perpendicular to u0; the theorem gives the exact pooled drift.

| eps | ||E[g]|| numeric | exact formula | ||v||_pi | numeric ratio | predicted constant |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 8.834695e-03 | 8.834695e-03 | 1.924501e-02 | 4.590642e-01 | 4.592793e-01 |
| 0.01 | 8.838793e-04 | 8.838793e-04 | 1.924501e-03 | 4.592772e-01 | 4.592793e-01 |
| 0.001 | 8.838834e-05 | 8.838834e-05 | 1.924501e-04 | 4.592793e-01 | 4.592793e-01 |

alpha>0 counterexample (r1=2*r0+5): alpha=2.000, ||v||_pi=1.156e-16, ||E[g]||_pi=0.500000
The exact formula holds, but the parallel component is O(1); the distance-to-orbit bound is only claimed for alpha<0.
## 21. General multi-prompt convergence: defect floor B (Corollary 8.5m)

Population std, balanced mixture, pi uniform, r0=(0,1,2), G=2. B is the POINTWISE l_inf defect at this theta;
the corollary uses sup_theta B, so this table is illustrative, not a proof of the sup. Mirror gives E[g]=0, pointwise B=||gradJ||_inf.

| pair | ||E[g]||_pi | ||gradJ||_pi | B |
|---|---:|---:|---:|
| mirror: -2*r0+5 | 0.000000e+00 | 1.360828e-01 | 1.666667e-01 |
| aligned: r0 | 5.000000e-01 | 2.721655e-01 | 2.790391e-01 |
| perturbed mirror: -2*r0+5+0.1h | 8.834695e-03 | 1.364225e-01 | 1.674159e-01 |
## 22. Phase diagram of sign(C) for K=3 (test of Theorem 8.5i)

Grid over pi=(p0,p1,1-p0-p1) with p0,p1 in {1/20,...,19/20}; r0=(0,1,L); C computed exactly.
Theorem 8.5i predicts uniform pi is always positive; non-uniform pi can be negative for large L.

| L | grid points | C<0 fraction | min C | uniform C |
|---:|---:|---:|---:|---:|
| 2 | 171 | 0.000 | 0.0092 | 0.2222 |
| 5 | 171 | 0.000 | 0.0006 | 0.2222 |
| 10 | 171 | 0.099 | -0.0534 | 0.2222 |
| 20 | 171 | 0.251 | -0.2408 | 0.2222 |

## 23. Scale-bias homogeneity bound (Theorem 8.5n; not problem-class minimax)

For w=1/sigma and G=2, kappa(sigma)=(1-1/G)/sigma=0.5/sigma; |kappa-1| is unbounded as sigma->0.

| sigma | kappa=0.5/sigma | |kappa-1| |
|---:|---:|---:|---:|---:|
| 0.01 | 50.0000 | 49.0000 |
| 0.1 | 5.0000 | 4.0000 |
| 0.5 | 1.0000 | 0.0000 |
| 1.0 | 0.5000 | 0.5000 |
| 2.0 | 0.2500 | 0.7500 |
| 10.0 | 0.0500 | 0.9500 |

## 24. Multi-prompt budget M-scaling within the constructed family (Theorem 8.5o; not problem-class minimax)

Uniform mixture over M prompts; first two are the mirror pair, the rest constant rewards.
Within this constructed family: lower H*delta >= M*Delta/1.0125; upper H*delta <= 1.831*M for G=8, Delta=0.45.

| M | lower H*delta | upper H*delta (G=8) |
|---:|---:|---:|---:|---:|
| 2 | 0.8889 | 3.6620 |
| 4 | 1.7778 | 7.3240 |
| 8 | 3.5556 | 14.6480 |
| 16 | 7.1111 | 29.2960 |

## 25. Phase-boundary numerical sanity check for K=3, r0=(0,1,L)

Dense boundary grid p0,p2 in [0,0.05], p1=1-p0-p2; C computed exactly. This is a sanity check of the phase diagram, not a theorem about the exact threshold.

| L | min C | argmin (p0,p1,p2) |
|---:|---:|---|
| 4.0 | +0.000000e+00 | (0.0, 1.0, 0.0) |
| 4.6 | +0.000000e+00 | (0.0, 1.0, 0.0) |
| 4.7 | +0.000000e+00 | (0.0, 1.0, 0.0) |
| 4733/1000 | +0.000000e+00 | (0.0, 1.0, 0.0) |
| 4.8 | -1.421779e-06 | (0.00575, 0.9885, 0.00575) |
| 5.0 | -7.306321e-05 | (0.021, 0.95775, 0.02125) |

## 26. Hybrid normalization: bias-variance tradeoff (Theorem 8.5p)

K=2 mirror pair, c=10, p=0.5, G=8, s_glob=1. kappa_lambda=(1-lambda)(1-1/G)/s_glob;
B_lambda=lambda(1-1/G) E_q[gradJ_q/sigma_q]; for the mirror pair E_q=0, so B=0.

| lambda | kappa_lambda | ||B_lambda|| | ||kappa*gradJ+B|| | true ||drift|| |
|---:|---:|---:|---:|---:|
| 0.0 | 0.8750 | 0.0000 | 1.3921 | 1.3921 |
| 0.25 | 0.6562 | 0.0000 | 1.0441 | 1.0441 |
| 0.5 | 0.4375 | 0.0000 | 0.6961 | 0.6961 |
| 0.75 | 0.2188 | 0.0000 | 0.3480 | 0.3480 |
| 1.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Non-mirror pair: r0=(0,1,2), r1=-2*r0+5+0.1*h, pi uniform, G=2, s_glob=1.
Here E_q[gradJ_q/sigma_q] != 0, so B_lambda > 0 and increases with lambda while kappa decreases.

| lambda | kappa_lambda | ||B_lambda|| | ||kappa*gradJ+B|| | true ||drift|| |
|---:|---:|---:|---:|---:|
| 0.0 | 0.5000 | 0.000000e+00 | 6.821127e-02 | 6.821127e-02 |
| 0.25 | 0.3750 | 7.362246e-04 | 5.120268e-02 | 5.120268e-02 |
| 0.5 | 0.2500 | 1.472449e-03 | 3.421514e-02 | 3.421514e-02 |
| 0.75 | 0.1250 | 2.208674e-03 | 1.731074e-02 | 1.731074e-02 |
| 1.0 | 0.0000 | 2.944898e-03 | 2.944898e-03 | 2.944898e-03 |

