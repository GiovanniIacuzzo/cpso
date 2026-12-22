# Analytic step

[Manual](index.md) · [API](api.md) · [Numerical verification](verification.md) · [Worked examples](examples.md)

The equation numbers refer to [Orlando and Ricciardello, Optimization Letters 15, 2005–2015 (2021)](https://doi.org/10.1007/s11590-020-01671-3).
For each particle the solver computes the two characteristic roots, chooses
the solution for distinct or repeated roots, and evaluates both the position
and its time derivative. Each interval starts from the previous endpoint.

## Notation in the source files

| Paper | Source | Meaning |
|---|---|---|
| $N_p,n,N$ | `N_p`, `n`, `N` | Particles, dimensions and intervals |
| $p_k,\dot p_k$ | `p_k`, `p_dot_k` | Position and velocity at $k\,dt$ |
| $p_{ib},p_{gb}$ | `p_ib`, `p_gb` | Best positions for this particle and the swarm |
| $c_c,c_s,r_1,r_2$ | `c_c`, `c_s`, `r_1`, `r_2` | Attraction coefficients and sampled multipliers |
| $\mu_k,f_k$ | `mu_k`, `f_k` | Inertia and forcing |
| $\omega_k^2,\omega_k,\zeta_k$ | `omega_k_sq`, `omega_k`, `zeta_k` | Squared frequency, frequency and damping ratio |
| $f_k/\omega_k^2$ | `particular` | Constant particular solution for positive frequency |
| $\lambda_1^k,\lambda_2^k,\bar\lambda^k$ | `lambda_1_k`, `lambda_2_k`, `lambda_bar_k` | Characteristic roots and their repeated value |
| $c_1^k,c_2^k$ | `c_1_k`, `c_2_k` | Constants of integration at the chosen time origin |
| $p_{k+1},\dot p_{k+1}$ | `p_next`, `p_dot_next` | Unprojected endpoint of the interval |

[Python](../python/src/cpso/_step.py) · [MATLAB](../matlab/+cpso/+internal/advance.m) · [C++17](../cpp/include/cpso/cpso.hpp)

## Forcing and roots

Freeze Eq. (5) at $t_k=k\,dt$ and use Eq. (6).

$$
f_k=c_c r_1 p_{ib}(t_k)+c_s r_2 p_{gb}(t_k),
$$

$$
\omega_k^2=c_c r_1+c_s r_2,\qquad
\zeta_k=\frac{1-\mu_k}{2\omega_k}.
$$

The line following Eq. (9) omits both random multipliers. This implementation
uses the forcing in Eq. (5) with the same draws as in Eq. (6).
When $p_k=p_{ib}=p_{gb}$ and $\dot p_k=0$, the forcing balances
$\omega_k^2p_k$ and the particle stays at rest.

Solve Eq. (9) with $p(t_k)=p_k$ and $\dot p(t_k)=\dot p_k$.
The two roots in Eq. (13) are

$$
\lambda_1^k=-\omega_k\left(\zeta_k+\sqrt{\zeta_k^2-1}\right),
\qquad
\lambda_2^k=-\omega_k\left(\zeta_k-\sqrt{\zeta_k^2-1}\right).
$$

The square root is complex when $\zeta_k<1$. Both conjugate roots and
distinct real roots use the first case below. The prose immediately after
Eq. (13) assigns the two cases in the opposite order to step V of the
printed pseudocode. The denominator of Eq. (15) requires distinct roots.

## Case 1 · Distinct roots

For $\lambda_1^k\ne\lambda_2^k$, Eq. (15) in absolute time gives

$$
c_1^k=
\frac{(p_k-f_k/\omega_k^2)\lambda_2^k-\dot p_k}
{(\lambda_2^k-\lambda_1^k)\exp(\lambda_1^k t_k)},
$$

$$
c_2^k=
\frac{\dot p_k-(p_k-f_k/\omega_k^2)\lambda_1^k}
{(\lambda_2^k-\lambda_1^k)\exp(\lambda_2^k t_k)}.
$$

Equation (14) and its time derivative give

$$
p(t)=c_1^k\exp(\lambda_1^k t)+c_2^k\exp(\lambda_2^k t)+\frac{f_k}{\omega_k^2},
$$

$$
\dot p(t)=\lambda_1^k c_1^k\exp(\lambda_1^k t)
+\lambda_2^k c_2^k\exp(\lambda_2^k t).
$$

The two exponentials in the denominators cancel against the corresponding
factors in the solution at $t=t_k+dt$. The solver therefore evaluates
Eq. (15) at the local origin and Eq. (14) at local time $dt$.
This avoids dividing by very small exponentials late in a run.
The sum of conjugate terms is real.

## Case 2 · Repeated root

When $\lambda_1^k=\lambda_2^k=\bar\lambda^k$ and $\omega_k>0$ the system
is critically damped. With the local origin $\tau=t-t_k$, Eq. (17) at
$\tau=0$ and Eq. (18) give

$$
c_1^k=p_k-\frac{f_k}{\omega_k^2},\qquad
c_2^k=\dot p_k-\bar\lambda^k\left(p_k-\frac{f_k}{\omega_k^2}\right).
$$

Equation (16) and its derivative at $\tau=dt$ are

$$
p_{k+1}=(c_1^k+c_2^k\,dt)\exp(\bar\lambda^k dt)+\frac{f_k}{\omega_k^2},
$$

$$
\dot p_{k+1}=\left[c_2^k+\bar\lambda^k(c_1^k+c_2^k\,dt)\right]
\exp(\bar\lambda^k dt).
$$

To check the time origin independently, the [absolute-time test](../python/tests/test_paper.py)
uses Eq. (17) at nonzero $t_k$,

$$
c_{1,\mathrm{abs}}^k=
\left[\left(p_k-\frac{f_k}{\omega_k^2}\right)(1+\bar\lambda^k t_k)
-\dot p_k t_k\right]\exp(-\bar\lambda^k t_k).
$$

Substitution of $\tau=t-t_k$ into Eq. (16) also multiplies the local
$c_2^k$ by $\exp(-\bar\lambda^k t_k)$ in absolute time. That factor is
absent from the printed Eq. (18). The production solver uses local time
throughout, so its initial conditions are exactly those of Eq. (9).
The test checks both endpoints including position and velocity.

## Numerical details

- The solver compares the two computed roots for equality. It never switches a distinct pair to the critical formula based on a tolerance.
- For real distinct roots with $|\lambda_2^k-\lambda_1^k|dt<10^{-4}$ the two terms in Eq. (14) can nearly cancel. The code regroups their sum using `expm1(z)` for $\exp(z)-1$. It uses the two identities $c_1^k+c_2^k=p_k-f_k/\omega_k^2$ and $\lambda_1^k c_1^k+\lambda_2^k c_2^k=\dot p_k$ at local time zero. This changes only how the sum is evaluated.
- If $\omega_k=0$, the chosen forcing also vanishes. The ratios in Eqs. (6) and (14) are undefined. Eq. (5) then directly gives roots $-(1-\mu_k)$ and zero, with particular solution zero. The same two cases above handle the limit.

## Swarm conventions

1. Draw each coordinate uniformly inside its bounds and each initial velocity uniformly within plus or minus 10% of the coordinate width. The paper requires random initialization and leaves the velocity range unspecified.
2. Evaluate the initial population. Save $p_{ib}$ and $p_{gb}$. Use Eq. (3) with the fraction $k/(N-1)$ for $k=0,\ldots,N-1$ when $N>1$. With one interval use $\mu_{\max}$.
3. Draw $r_1,r_2$ independently per particle, shared across its coordinates. Freeze the best positions during the interval and compute the endpoints as in Eqs. (8)–(11).
4. Before evaluation, project coordinates outside the box onto their nearest bound, keeping the computed velocity. This library convention can interrupt positional continuity at a boundary. The analytic solution describes the motion before projection.
5. Update memories only for strict improvement. Append the best cost and stop after $N$ intervals.

The cosine in the [modified Rastrigin experiment](experiment.md) belongs to Eq. (19),
which defines the objective. All three particle updates use exponentials.
