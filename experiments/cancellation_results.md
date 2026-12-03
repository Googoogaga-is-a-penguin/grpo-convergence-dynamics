# Two-context cancellation experiment

Context 0: r=(1,0); context 1: r=(0,10); shared p for action 1.
J(p)=5-4.5p, grad J (w.r.t. logits) = -4.5 p(1-p) (1,-1).

## Exact drift vs G (delta=0)

| G | p | std drift | raw drift | grad J |
|---:|---:|---:|---:|---:|
| 2 | 0.3 | 6.939e-18 | -0.4725 | -0.9450 |
| 2 | 0.5 | 0.000e+00 | -0.5625 | -1.1250 |
| 2 | 0.7 | -3.469e-18 | -0.4725 | -0.9450 |
| 3 | 0.3 | -2.429e-17 | -0.6300 | -0.9450 |
| 3 | 0.5 | 6.939e-18 | -0.7500 | -1.1250 |
| 3 | 0.7 | 4.077e-17 | -0.6300 | -0.9450 |
| 4 | 0.3 | -5.725e-17 | -0.7087 | -0.9450 |
| 4 | 0.5 | -1.735e-18 | -0.8438 | -1.1250 |
| 4 | 0.7 | 8.413e-17 | -0.7088 | -0.9450 |
| 5 | 0.3 | 6.072e-17 | -0.7560 | -0.9450 |
| 5 | 0.5 | -8.674e-19 | -0.9000 | -1.1250 |
| 5 | 0.7 | -3.307e-17 | -0.7560 | -0.9450 |
| 6 | 0.3 | -5.291e-17 | -0.7875 | -0.9450 |
| 6 | 0.5 | -5.421e-18 | -0.9375 | -1.1250 |
| 6 | 0.7 | 8.858e-17 | -0.7875 | -0.9450 |
| 8 | 0.3 | -2.155e-16 | -0.8269 | -0.9450 |
| 8 | 0.5 | -7.806e-18 | -0.9844 | -1.1250 |
| 8 | 0.7 | 2.081e-16 | -0.8269 | -0.9450 |

## Effect of delta (G=6)

| delta | std drift_1 | grad J_1 |
|---:|---:|---:|
| 0e+00 | -5.421e-18 | -1.1250 |
| 1e-06 | -5.259e-13 | -1.1250 |
| 1e-04 | -5.253e-09 | -1.1250 |
| 1e-03 | -5.253e-07 | -1.1250 |
| 1e-02 | -5.251e-05 | -1.1250 |

## Stochastic simulation: standard per-prompt std vs global-std

Grid G=8, delta=1e-3, step size eta=0.05 on the logit, 2000 steps.
Initial p=0.95; optimum is p=0 (boundary).

| algorithm | p_final | J(p_final) | J* - J |
|---|---:|---:|---:|
| standard per-prompt std | 0.9382 | 0.7783 | 4.2217 |
| global-std / unstandardized | 0.0029 | 4.9868 | 0.0132 |

Note: the standard per-prompt std drift is exactly zero at delta=0; with the
quadratic smoothing s_delta=sqrt(s^2+delta^2) and delta=1e-3 it is O(delta^2),
so the algorithm moves very slowly.  With the additive smoothing s+delta
(TRL default) it is O(delta); see verify_defect_law.py.  Global-std has an O(1) drift.


## Finite-step gap (5 seeds, eta_n=0.5/sqrt(n), G=8, delta=1e-3)

| N | standard per-prompt std gap | global-std gap |
|---:|---:|---:|
| 100 | 4.2613 | 0.5607 |
| 400 | 4.2570 | 0.0894 |
| 1600 | 4.2503 | 0.0359 |

