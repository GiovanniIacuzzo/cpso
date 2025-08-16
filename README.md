# Continuous Particle Swarm Optimization (CPSO)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()


Implementazione del **Continuous Particle Swarm Optimization (CPSO)** con supporto a **parallelismo a isole** in Python.  
[[Optimization Letters]](https://link.springer.com/article/10.1007/s11590-020-01671-3).

---

## 🔹 Teoria

Il **Particle Swarm Optimization (PSO)** classico (Eberhart & Kennedy, 1995) è un algoritmo evolutivo che aggiorna le posizioni delle particelle in modo discreto:

\[
v_{i}^{k+1} = \mu v_{i}^k + c_c r_1 (p_{ib} - p_i^k) + c_s r_2 (p_{gb} - p_i^k)
\]
\[
p_i^{k+1} = p_i^k + v_i^{k+1}
\]

dove:
- \( \mu \) = peso di inerzia,
- \( c_c, c_s \) = costanti cognitive e sociali,
- \( r_1, r_2 \) = numeri casuali,
- \( p_{ib} \) = best personale,
- \( p_{gb} \) = best globale.

---

### CPSO: formulazione continua

Nella versione continua, il passo discreto viene sostituito con un **modello differenziale continuo**:

\[
\ddot{p}(t) + (1-\mu(t)) \dot{p}(t) + (c_c r_1(t) + c_s r_2(t)) p(t) = f(t)
\]

con:
- \( f(t) = c_c r_1(t) p_{ib}(t) + c_s r_2(t) p_{gb}(t) \),
- interpretazione come **oscillatore armonico smorzato** con frequenza \( \omega \) e damping ratio \( \zeta \).

La soluzione analitica porta ad aggiornamenti basati su esponenziali e combinazioni lineari (\(\lambda_1, \lambda_2\)), che garantiscono **convergenza più rapida e stabile** rispetto a PSO discreto.

---

### Vantaggi di CPSO
- Convergenza più veloce.  
- Maggior robustezza in problemi multimodali (es. Rastrigin).  
- Migliori risultati rispetto a PSO e GA.

---

## 🔹 Implementazione

La libreria è composta da tre moduli principali:

- `cpso/optimizer.py` → implementa la classe `CPSO` per singola isola.  
- `cpso/parallel/master.py`, `cpso/parallel/worker.py` → implementa `master()` e `worker()` per il parallelismo a isole (multi-processo).  
- `cpso/benchmarks.py` → funzioni benchmark standard (Sphere, Rastrigin, Rosenbrock, Ackley, Griewank).  

---

## 🔹 Installazione

Clona la repo e installa in modalità sviluppo:

```bash
git clone https://github.com/GiovanniIacuzzo/cpso.git
cd cpso
pip install -e .
```

Successivamente installa le dipendenze usando:

```bash
conda env create -f environment.yml
conda activate CPSO-environment
```

Controlla che tutto sia installato correttamente:

```bash
python -c "import numpy, matplotlib, torch, tqdm; print('OK')"
```

Adesso puoi lanciare i test:

```bash
python run_benchmarks.py
```

---

##  Contatti

Per domande, chiarimenti o collaborazioni, puoi contattarmi a:  
📧 **[giovanni.iacuzzo@unikorestudent.it](mailto:giovanni.iacuzzo@unikorestudent.it)**

---

##  Licenza

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Questo progetto è distribuito sotto la licenza **MIT License**.  
Consulta il file [`LICENSE`](LICENSE) per i termini completi.

