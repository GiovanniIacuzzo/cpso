import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import torch

# --- Funzione obiettivo di esempio ---
def sphere(x):
    # x: tensor di shape (particles, dim)
    return torch.sum(x**2, dim=1)

# --- CPSO importato o definito qui ---
from optimizer import CPSO

# --- Setup CPSO ---
dim = 2
options = {
    "particles": 30,
    "mu_max": 0.9,
    "mu_min": 0.4,
    "dt": 1.0,
    "Cognitive_constant": 2.05,
    "Social_constant": 2.05,
    "max_velocity": None,
    "epsilon": 0.01,
    "verbose": 0,
    "seed": 42,
}
cpso = CPSO(objective_fn=sphere, dim=dim, lb=-5, ub=5, options=options)

# --- Colleziono posizioni per tutte le iterazioni ---
positions_history = []

def callback(c, iter_idx):
    # Salva le posizioni delle particelle ad ogni iterazione
    positions_history.append(c.positions.cpu().numpy())

# Run CPSO con callback
cpso.run(max_iters=100, callback=callback)

positions_history = np.array(positions_history)  # shape: (iters, particles, dim)

# --- Setup animazione ---
fig, ax = plt.subplots(figsize=(6,6))
scat = ax.scatter([], [], c='blue', s=50, label='Particles')
best_point, = ax.plot([], [], 'ro', markersize=8, label='Global Best')
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Continuous Particle Swarm Optimization")
ax.legend()

def init():
    scat.set_offsets(np.empty((0, 2)))
    best_point.set_data([], [])
    return scat, best_point

def animate(i):
    pos = positions_history[i]
    scat.set_offsets(pos)
    # Passa il best globale come lista di lunghezza 1
    best_point.set_data([cpso.global_best_position[0].item()],
                        [cpso.global_best_position[1].item()])
    return scat, best_point


ani = FuncAnimation(fig, animate, frames=len(positions_history), init_func=init, blit=True, interval=100)

# --- Salva GIF ---
ani.save("cpso_animation.gif", writer=PillowWriter(fps=10))
plt.show()
