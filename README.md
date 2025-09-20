# Continuous Particle Swarm Optimization (CPSO)

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)]()
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![GitHub stars](https://img.shields.io/github/stars/GiovanniIacuzzo/cpso?style=social)]()
[![GitHub forks](https://img.shields.io/github/forks/GiovanniIacuzzo/cpso?style=social)]()

<p align="center"> This is the **Italian version by default**. Switch to: <a href="README_En.md">🇬🇧 English</a> </p>

✨ **Continuous Particle Swarm Optimization (CPSO)** è una potente variante del classico PSO con supporto a **parallelismo a isole** in Python.  
Riferimento scientifico: [[Optimization Letters]](https://link.springer.com/article/10.1007/s11590-020-01671-3).

<div align="center">

<img src="img/cpso_animation.gif" alt="CPSO Animation" width="400"/>

<p style="text-align:center; font-style: italic; font-size: 0.9em;">
Animazione illustrativa del comportamento di uno sciame di particelle in CPSO.
</p>

</div>

---

## 🔹 Teoria

Il **Particle Swarm Optimization (PSO)** classico (Eberhart & Kennedy, 1995) è un algoritmo evolutivo che aggiorna le posizioni delle particelle in modo discreto:

$$
v_{i}^{k+1} = \mu v_{i}^k + c_c r_1 (p_{ib} - p_i^k) + c_s r_2 (p_{gb} - p_i^k)
$$

$$
p_i^{k+1} = p_i^k + v_i^{k+1}
$$

dove:  
- $\mu$ = peso di inerzia  
- $c_c, c_s$ = costanti cognitive e sociali  
- $r_1, r_2$ = numeri casuali  
- $p_{ib}$ = best personale  
- $p_{gb}$ = best globale  

---

## 🔹 Continuous PSO (CPSO): formulazione matematica

In questa sezione viene introdotto il modello **continuo di PSO**, dove la dinamica dello sciame è descritta come funzione continua del tempo nell'intervallo \([0, T]\).

### 1 Dal PSO discreto al continuo

Nel PSO standard, la velocità viene aggiornata secondo:

$$
v_i^{\lambda+1} - v_i^\lambda = (\mu - 1)v_i^\lambda + c_c r_1 (p_{ib} - p_i^\lambda) + c_s r_2 (p_{gb} - p_i^\lambda)
$$

Se consideriamo l'incremento temporale come infinitesimale \(dt \to 0\), otteniamo il limite continuo:

- La velocità diventa la derivata della posizione: $\dot{p}_i(t)$  
- L'accelerazione diventa la derivata seconda: $\ddot{p}_i(t)$  


Quindi la posizione nello spazio di ricerca n-dimensionale è descritta come:

$$
p(t) = [x_1(t), x_2(t), \dots, x_n(t)], \quad t \in [0, T]
$$

### 2 Equazione differenziale continua

Scrivendo la velocità come derivata della posizione, si ottiene:

$$
\begin{cases}
\ddot{p}(t) + (1-\mu(t)) \dot{p}(t) + (c_c r_1(t) + c_s r_2(t)) p(t) = f(t) \\
p(0) = p_0, \quad \dot{p}(0) = \dot{p}_0
\end{cases}
$$

dove:

$$
f(t) = c_c r_1(t) p_{ib}(t) + c_s r_2(t) p_{gb}(t)
$$

- $p_{ib}(t)$ = best personale della particella  
- $p_{gb}(t)$ = best globale dello sciame  
- $r_1(t), r_2(t) \in [0,1]^n$ = funzioni randomiche uniformi  
- $\mu(t) \in [\mu_{\min}, \mu_{\max}]$ = peso di inerzia  
 

### 3 Oscillatore armonico smorzato

Definiamo:

$$
\begin{cases}
2\zeta(t) \omega(t) = 1 - \mu(t) \\
\omega(t)^2 = c_c r_1(t) + c_s r_2(t)
\end{cases}
$$

Allora l'equazione diventa:

$$
\begin{cases}
\ddot{p}(t) + 2 \zeta(t) \omega(t) \dot{p}(t) + \omega(t)^2 p(t) = f(t) \\
p(0) = p_0, \quad \dot{p}(0) = \dot{p}_0
\end{cases}
$$

Questo descrive un **oscillatore armonico smorzato** con frequenza angolare \(\omega(t)\) e damping ratio \(\zeta(t)\).

### 4 Soluzione a intervalli costanti
Supponiamo $\zeta(t)$ e $\omega(t)$ costanti a tratti su $N$ sotto-intervalli di ampiezza $dt = T/N$:


$$
\zeta(t) = \zeta_k, \quad \omega(t) = \omega_k, \quad t \in [k dt, (k+1) dt], \quad k = 0, \dots, N-1
$$

Il problema locale su ciascun intervallo diventa:

$$
\begin{cases}
\ddot{p}(t) + 2 \zeta_k \omega_k \dot{p}(t) + \omega_k^2 p(t) = f_k \\
p(k dt) = p_k, \quad \dot{p}(k dt) = \dot{p}_k
\end{cases}
$$

### 5 Soluzione generale

Le radici dell’equazione caratteristica sono:

$$
\lambda_1^k = -\omega_k \left(\zeta_k + \sqrt{\zeta_k^2 - 1}\right), \quad
\lambda_2^k = -\omega_k \left(\zeta_k - \sqrt{\zeta_k^2 - 1}\right)
$$

- **Sotto-smorzato:** \($\zeta < 1$)  
- **Criticamente smorzato:** \($\zeta = 1$)  
- **Sovra-smorzato:** \($\zeta > 1$)  

La soluzione su ogni intervallo è:

- Caso generale ($\lambda_1^k \neq \lambda_2^k$):

$$
p_{[k]}(t) = c_1^k e^{\lambda_1^k t} + c_2^k e^{\lambda_2^k t} + \frac{f_k}{\omega_k^2}
$$

- Caso critico ($\lambda_1^k = \lambda_2^k = \bar{\lambda}^k$):

$$
p_{[k]}(t) = (c_1^k + c_2^k) e^{\bar{\lambda}^k t} + \frac{f_k}{\omega_k^2}
$$

I coefficienti $c_1^k, c_2^k$ sono determinati dalle condizioni iniziali per garantire continuità tra gli intervalli.

---

## 🔹 Confronto sperimentale: CPSO vs PSO vs GA

Per validare l’efficacia di **CPSO**, abbiamo confrontato le performance con **PSO** e **Genetic Algorithm (GA)** sul problema classico **Rastrigin 3D**.  
L’esperimento misura la **probabilità di successo** ( $\hat{p}$ ) e il **tempo computazionale** al variare del numero di particelle/individui.

<div align="center">

<table>
<tr>
<td align="center">
<img src="img/convergenza_CPSO_PSO_GA_Rastrigin.png" alt="Probabilità di successo" width="400"/>
<br>
<em>Probabilità stimata di trovare il minimo globale</em>
</td>
<td align="center">
<img src="img/Tempo_computazionale.png" alt="Tempo computazionale" width="400"/>
<br>
<em>Tempo medio di calcolo (s) al variare delle particelle</em>
</td>
</tr>
</table>

</div>

---

## 🔹 Implementazione

La libreria è strutturata in moduli chiave:

| Modulo | Funzione |
|--------|---------|
| `cpso/optimizer.py` | Classe `CPSO` per singola isola |
| `cpso/parallel/parallelCPSO.py` | Master per parallelismo a isole |
| `cpso/parallel/worker.py` | Worker multiprocess per ottimizzazione distribuita |

--- 

## 🔹 Confronto parallelo: Speedup ed Efficienza


Abbiamo confrontato la versione **seriale** di CPSO con la versione **parallela multi-job** utilizzando diverse configurazioni di job.  
I grafici riportano:

- **Speedup**: rapporto tra il tempo della versione seriale e quello della versione parallela.  
- **Efficienza**: speedup normalizzato per il numero di job, misura quanto bene il parallelismo scala.

<div align="center">

<table>
<tr>
<td><img src="img/Speedup_CPSO.png" alt="Speedup CPSO" width="400"/></td>
<td><img src="img/Efficency_CPSO.png" alt="Efficiency CPSO" width="400"/></td>
</tr>
<tr>
<td colspan="2" style="text-align:center; font-style: italic; font-size: 0.9em;">
Speedup ed efficienza della versione parallela di CPSO al variare del numero di job. Notare come oltre un certo numero di job l'efficienza diminuisce a causa di overhead e saturazione dei core.
</td>
</tr>
</table>

</div>

<div style="border-left: 4px solid red; padding: 12px 15px; background-color: #ffe6e6; margin: 10px 0; font-size: 14px; line-height: 1.6;">
<strong>⚠️ Interpretazione dei risultati:</strong>

<p>Lo <strong>speedup</strong> cresce fino a un certo numero di job (tipicamente fino al numero di core fisici disponibili).</p>
<p>L’<strong>efficienza</strong> tende a decrescere quando si supera il numero ottimale di job a causa di <strong>overhead di sincronizzazione</strong> e riduzione delle particelle per isola.</p>
<p>Su Mac M1, il miglior compromesso tra tempo di esecuzione e qualità della soluzione si ottiene tra 4 e 8 job.</p>
</div>

---

## 🔹 Installazione

Clona la repo:

```bash
git clone https://github.com/GiovanniIacuzzo/cpso.git
cd cpso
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

Adesso puoi lanciare i test!

---

##  Contatti

Per domande, chiarimenti o collaborazioni, puoi contattarmi a:  
📧 **[giovanni.iacuzzo@unikorestudent.it](mailto:giovanni.iacuzzo@unikorestudent.it)**

---

## Licenza

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

Questo progetto è distribuito sotto la licenza **Apache License 2.0**.  
Consulta il file [`LICENSE`](LICENSE) per i termini completi o visita [Apache 2.0 License](http://www.apache.org/licenses/LICENSE-2.0).
