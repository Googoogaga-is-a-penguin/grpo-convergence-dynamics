# Non-conservativity of per-prompt std GRPO

Single prompt, 3 actions, r=(1,0,1/2), theta*=(log 2,0,0) (pi=(1/2,1/4,1/4)).

## 1. Exact rational computation (population drift)

J = 5/8 = 0.6250000000
d = r - J = ('3/8', '-5/8', '-1/8')
sigma^2 = 11/64 = 0.1718750000
N = sum pi_a d_a^2 pi_b d_b eps_ab = -1/128 = -7.8125000000e-03
curl = -C N / (2 sigma^3) = 0.047967713910

## 2. Numerical curl of the population field

numerical curl = 0.047967713912
exact formula  = 0.047967713910
difference     = +1.924e-12

## 3. Finite-G sample std (full-group, exact enumeration)

| G | delta | curl | nonzero |
|---:|---:|---:|:---:|
| 2 | 0e+00 | +6.250000e-02 | yes |
| 2 | 1e-03 | +6.249913e-02 | yes |
| 4 | 0e+00 | +9.071310e-02 | yes |
| 4 | 1e-03 | +9.071164e-02 | yes |
| 6 | 0e+00 | +8.666905e-02 | yes |
| 6 | 1e-03 | +8.666770e-02 | yes |
| 8 | 0e+00 | +7.997377e-02 | yes |
| 8 | 1e-03 | +7.997261e-02 | yes |

Note: G=8 uses 3^8=6561 groups per drift evaluation; G=8 is the largest here.

## 4. Binary vs non-binary and multi-prompt curl

| case | rewards | max abs curl over grid | nonzero |
|---|---|---:|:---:|
| binary single (1,0,0) | [(1.0, 0.0, 0.0)] | 8.327e-11 | no |
| binary single (1,1,0) | [(1.0, 1.0, 0.0)] | 5.551e-11 | no |
| binary multi | [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)] | 3.469e-11 | no |
| binary multi 2 | [(1.0, 1.0, 0.0), (0.0, 0.0, 1.0)] | 3.123e-11 | no |
| non-binary multi | [(1.0, 0.0, 0.0), (0.0, 0.0, 0.5)] | 5.551e-11 | no |
| non-binary multi 2 | [(1.0, 0.0, 0.5), (0.0, 1.0, 0.0)] | 4.103e-02 | yes |

Binary rewards give curl 0 (numerically); non-binary multi-prompt can give nonzero.
The non-binary multi-prompt case is numerical only; the theorem is single-prompt.

