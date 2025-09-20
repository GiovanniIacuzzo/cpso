# Continuous Particle Swarm Optimization (CPSO)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)]()
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![GitHub stars](https://img.shields.io/github/stars/GiovanniIacuzzo/cpso?style=social)]()
[![GitHub forks](https://img.shields.io/github/forks/GiovanniIacuzzo/cpso?style=social)]()

<p align="center"> Questa è la **versione inglese**. Passa a: <a href="README.md">🇮🇹 Italiano</a> </p>

✨ **Continuous Particle Swarm Optimization (CPSO)** is a powerful variant of the classic PSO with support for **island parallelism** in Python.
Scientific reference: [[Optimization Letters]](https://link.springer.com/article/10.1007/s11590-020-01671-3).

<div align="center">

<img src="img/cpso_animation.gif" alt="CPSO Animation" width="400"/>

<p style="text-align:center; font-style: italic; font-size: 0.9em;">
Illustrative animation of the behavior of a particle swarm in CPSO.
</p>

</div>

---

## 🔹 Theory

Classic **Particle Swarm Optimization (PSO)** (Eberhart & Kennedy, 1995) is an evolutionary algorithm that updates particle positions in a discrete manner:

$$
v_{i}^{k+1} = \mu v_{i}^k + c_c r_1 (p_{ib} - p_i^k) + c_s r_2 (p_{gb} - p_i^k)
$$

$$
p_i^{k+1} = p_i^k + v_i^{k+1}
$$

where:
- $\mu$ = inertia weight
- $c_c, c_s$ = cognitive and social constants
- $r_1, r_2$ = random numbers
- $p_{ib}$ = personal best
- $p_{gb}$ = global best

---

## 🔹 Continuous PSO (CPSO): Mathematical Formulation

This section introduces the **continuous PSO model**, where the swarm dynamics are described as a continuous function of time in the interval \([0, T]\).

### 1 From Discrete to Continuous PSO

In standard PSO, velocity is updated according to:

$$
v_i^{\lambda+1} - v_i^\lambda = (\mu - 1)v_i^\lambda + c_c r_1 (p_{ib} - p_i^\lambda) + c_s r_2 (p_{gb} - p_i^\lambda)
$$

If we consider the time increment as infinitesimal \(dt \to 0\), we obtain the continuous limit:

- Velocity becomes the derivative of position: $\dot{p}_i(t)$
- Acceleration becomes the second derivative: $\ddot{p}_i(t)$

Thus, the position in the n-dimensional search space is described as:

$$
p(t) = [x_1(t), x_2(t), \dots, x_n(t)], \quad t \in [0, T]
$$

### 2 Continuous Differential Equation

Writing velocity as the derivative of position yields:

$$
\begin{cases}
\ddot{p}(t) + (1-\mu(t)) \dot{p}(t) + (c_c r_1(t) + c_s r_2(t)) p(t) = f(t) \\
p(0) = p_0, \quad \dot{p}(0) = \dot{p}_0
\end{cases}
$$

where:

$$
f(t) = c_c r_1(t) p_{ib}(t) + c_s r_2(t) p_{gb}(t)
$$

- $p_{ib}(t)$ = particle's personal best
- $p_{gb}(t)$ = swarm's global best
- $r_1(t), r_2(t) \in [0,1]^n$ = uniform random functions
- $\mu(t) \in [\mu_{\min}, \mu_{\max}]$ = inertia weight

### 3 Damped Harmonic Oscillator

Let's define:

$$
\begin{cases}
2\zeta(t) \omega(t) = 1 - \mu(t) \\
\omega(t)^2 = c_c r_1(t) + c_s r_2(t)
\end{cases}
$$

Then the equation becomes:

$$
\begin{cases}
\ddot{p}(t) + 2 \zeta(t) \omega(t) \dot{p}(t) + \omega(t)^2 p(t) = f(t) \\
p(0) = p_0, \quad \dot{p}(0) = \dot{p}_0
\end{cases}
$$

This describes a **damped harmonic oscillator** with angular frequency \(\omega(t)\) and damping ratio \(\zeta(t)\).

### 4 Solution with Constant Intervals
Assume $\zeta(t)$ and $\omega(t)$ are piecewise constant over $N$ sub-intervals of width $dt = T/N$:

$$
\zeta(t) = \zeta_k, \quad \omega(t) = \omega_k, \quad t \in [k dt, (k+1) dt], \quad k = 0, \dots, N-1
$$

The local problem on each interval becomes:

$$
\begin{cases}
\ddot{p}(t) + 2 \zeta_k \omega_k \dot{p}(t) + \omega_k^2 p(t) = f_k \\
p(k dt) = p_k, \quad \dot{p}(k dt) = \dot{p}_k
\end{cases}
$$

### 5 General Solution

The roots of the characteristic equation are:

$$
\lambda_1^k = -\omega_k \left(\zeta_k + \sqrt{\zeta_k^2 - 1}\right), \quad
\lambda_2^k = -\omega_k \left(\zeta_k - \sqrt{\zeta_k^2 - 1}\right)
$$

- **Underdamped:** \($\zeta < 1$)
- **Critically damped:** \($\zeta = 1$)
- **Overdamped:** \($\zeta > 1$)

The solution on each interval is:

- General case ($\lambda_1^k \neq \lambda_2^k$):

$$
p_{[k]}(t) = c_1^k e^{\lambda_1^k t} + c_2^k e^{\lambda_2^k t} + \frac{f_k}{\omega_k^2}
$$

- Critical case ($\lambda_1^k = \lambda_2^k = \bar{\lambda}^k$):

$$
p_{[k]}(t) = (c_1^k + c_2^k) e^{\bar{\lambda}^k t} + \frac{f_k}{\omega_k^2}
$$

The coefficients $c_1^k, c_2^k$ are determined by the initial conditions to ensure continuity between intervals.

---

## 🔹 Experimental comparison: CPSO vs PSO vs GA

To validate the effectiveness of **CPSO**, we compared its performance with **PSO** ([PySwarms](https://pyswarms.readthedocs.io/en/latest/)) and **Genetic Algorithm (GA)** ([DEAP](https://deap.readthedocs.io/en/master/)) on the classic **3D Rastrigin** problem.
 
The experiment measures the **success probability** ($\hat{p}$) and the **computational time** as a function of the number of particles/individuals.

<div align="center">

<table>
<tr>
<td align="center">
<img src="img/convergenza_CPSO_PSO_GA_Rastrigin.png" alt="Probabilità di successo" width="400"/>
<br>
<em>Estimated probability of finding the global minimum</em>
</td>
<td align="center">
<img src="img/Tempo_computazionale.png" alt="Tempo computazionale" width="400"/>
<br>
<em>Average calculation time (s) as the number of particles varies</em>
</td>
</tr>
</table>

</div>

---

## 🔹 Implementation

The library is structured into key modules:

| Module | Function |
|--------|---------|
| `cpso/optimizer.py` | `CPSO` class for a single island |
| `cpso/parallel/parallelCPSO.py` | Master for island parallelism |
| `cpso/parallel/worker.py` | Multiprocess worker for distributed optimization |

---

## 🔹 Parallel Comparison: Speedup and Efficiency

We compared the **serial** version of CPSO with the **multi-job parallel** version using different job configurations.  
The graphs show:

- **Speedup**: ratio between the runtime of the serial version and that of the parallel version.  
- **Efficiency**: speedup normalized by the number of jobs, measuring how well the parallelization scales.

<div align="center">

<table>
<tr>
<td><img src="img/Speedup_CPSO.png" alt="Speedup CPSO" width="400"/></td>
<td><img src="img/Efficency_CPSO.png" alt="Efficiency CPSO" width="400"/></td>
</tr>
<tr>
<td colspan="2" style="text-align:center; font-style: italic; font-size: 0.9em;">
Speedup and efficiency of the parallel CPSO version as a function of the number of jobs. Notice that beyond a certain number of jobs efficiency decreases due to overhead and core saturation.
</td>
</tr>
</table>

</div>

> ⚠️ **Interpretation of the results**
>
> - **Speedup** increases up to a certain number of jobs (typically up to the number of physical cores available).  
> - **Efficiency** tends to decrease when exceeding the optimal number of jobs due to **synchronization overhead** and reduction of particles per island.  
> - On a Mac M1, the best compromise between execution time and solution quality is achieved with 4 to 8 jobs.

---

## 🔹 Installation

Clone the repo:

```bash
git clone https://github.com/GiovanniIacuzzo/cpso.git
cd cpso
```

Then install the dependencies using:

```bash
conda env create -f environment.yml
conda activate CPSO-environment
```

Check that everything is installed correctly:

```bash
python -c "import numpy, matplotlib, torch, tqdm; print('OK')"
```

Now you can run the tests!

---

##  Contacts

For questions, clarifications, or collaborations, you can contact me at:
📧 **[giovanni.iacuzzo@unikorestudent.it](mailto:giovanni.iacuzzo@unikorestudent.it)**

---

## License

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

This project is distributed under the **Apache License 2.0**.  
See the [`LICENSE`](LICENSE) file for full terms or visit [Apache 2.0 License](http://www.apache.org/licenses/LICENSE-2.0).
