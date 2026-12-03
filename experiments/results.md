## 1. Unstandardized group-mean identity (bandit)

r=(1,0), p=0.5, delta=1e-9.  E[g_raw] should equal (1-1/G) grad J.

| G | E[g_raw]_1 | (1-1/G) grad J_1 | ratio |
|---:|---:|---:|---:|
| 2 | 0.1250000000 | 0.1250000000 | 1.00000000 |
| 3 | 0.1666666667 | 0.1666666667 | 1.00000000 |
| 4 | 0.1875000000 | 0.1875000000 | 1.00000000 |
| 8 | 0.2187500000 | 0.2187500000 | 1.00000000 |
| 16 | 0.2343750000 | 0.2343750000 | 1.00000000 |

## 2. Standardized drift: angle with grad J and best-scalar residual

r=(1.0,0.37,0.11), p=(0.5,0.3,0.2), delta=1e-2.
A nonzero angle means D_std is not a scalar multiple of grad J.

| G | ||D_std|| | ||grad J|| | angle (deg) | best-kappa residual | G * residual |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.430347 | 0.225474 | 0.6247 | 0.004692 | 0.014077 |
| 4 | 0.487731 | 0.225474 | 0.9904 | 0.008431 | 0.033722 |
| 5 | 0.518328 | 0.225474 | 1.5685 | 0.014188 | 0.070938 |
| 6 | 0.536167 | 0.225474 | 1.6996 | 0.015902 | 0.095414 |
| 7 | 0.547433 | 0.225474 | 1.6506 | 0.015768 | 0.110377 |
| 8 | 0.555065 | 0.225474 | 1.5384 | 0.014902 | 0.119213 |

## 3. H=2 stationary-point counterexample

One state, two actions, stationary softmax, payoff 3 if the two actions match, 1 otherwise.
J(p)=3-4p(1-p); p=1/2 is a stationary point with J=2 < 3=J*.

| p | J(p) | dJ/dp |
|---:|---:|---:|
| 0.00 | 3.000000 | -4.000000 |
| 0.25 | 2.250000 | -2.000000 |
| 0.50 | 2.000000 | 0.000000 |
| 0.75 | 2.250000 | 2.000000 |
| 1.00 | 3.000000 | 4.000000 |

## 4. Clipping flat region (fixed old policy)

p_old=0.5, epsilon=0.2, fixed advantages +1/-1.
For p>=0.6 the clipped surrogate is constant 0.2, while true J(p)=p increases.

| p | L_clip(p) | J_true(p) |
|---:|---:|---:|
| 0.30 | -0.400000 | 0.300000 |
| 0.50 | 0.000000 | 0.500000 |
| 0.60 | 0.200000 | 0.600000 |
| 0.70 | 0.200000 | 0.700000 |
| 0.80 | 0.200000 | 0.800000 |
| 0.90 | 0.200000 | 0.900000 |
| 1.00 | 0.200000 | 1.000000 |

## 5. Exploration lower bound

E[T_first] = 1/(1-(1-p)^G) for a 2-action bandit.

| p | G | E[T_first] |
|---:|---:|---:|
| 1e-01 | 4 | 2.9 |
| 1e-01 | 16 | 1.2 |
| 1e-02 | 4 | 25.4 |
| 1e-02 | 16 | 6.7 |
| 1e-03 | 4 | 250.4 |
| 1e-03 | 16 | 63.0 |
| 1e-04 | 4 | 2500.4 |
| 1e-04 | 16 | 625.5 |
