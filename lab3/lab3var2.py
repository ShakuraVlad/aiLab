import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from collections import deque

# Параметры эксперимента
N = 50
WIDTH, HEIGHT = 100, 65
RADIUS = 13
SEPARATION_RADIUS = 4
AVOID_RADIUS = 12
W_COHESION, W_ALIGNMENT, W_SEPARATION, W_AVOID = 0.045, 0.09, 0.8, 2.5
MAX_SPEED, MIN_SPEED = 2.0, 0.65
DT = 0.35
FISH_RADIUS = 0.9
SHOW_TRAILS = True
OBSTACLES = [(30, 22, 6), (55, 42, 9), (78, 20, 7), (22, 49, 5)]
rng = np.random.default_rng(42)

def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)

positions = []
while len(positions) < N:
    p = rng.uniform([FISH_RADIUS, FISH_RADIUS], [WIDTH-FISH_RADIUS, HEIGHT-FISH_RADIUS])
    if all(np.linalg.norm(p - [x,y]) > r+FISH_RADIUS for x,y,r in OBSTACLES):
        positions.append(p)
positions = np.array(positions)
angles = rng.uniform(0, 2*np.pi, N)
velocities = np.column_stack((np.cos(angles), np.sin(angles))) * MAX_SPEED
trails = [deque(maxlen=25) for _ in range(N)]

def safe_move(p, v):
    # Проверяем весь отрезок движения, а не только конечную точку.
    q = p + v * DT
    for axis, limit in enumerate((WIDTH, HEIGHT)):
        if q[axis] < FISH_RADIUS or q[axis] > limit-FISH_RADIUS:
            v[axis] *= -1
            q[axis] = np.clip(q[axis], FISH_RADIUS, limit-FISH_RADIUS)
    d = q-p
    for x,y,r in OBSTACLES:
        c = np.array([x,y])
        t = np.clip(np.dot(c-p,d)/max(np.dot(d,d),1e-12),0,1)
        if np.linalg.norm(p+t*d-c) <= r+FISH_RADIUS:
            # Отменяем опасный шаг и направляем рыбу наружу.
            return p.copy(), unit(p-c)*MAX_SPEED
    return q,v

def step():
    global positions, velocities
    new_p, new_v = positions.copy(), velocities.copy()
    for i,(p,v) in enumerate(zip(positions, velocities)):
        delta = positions-p
        dist = np.linalg.norm(delta,axis=1)
        neighbors = (dist < RADIUS) & (np.arange(N)!=i)
        close = neighbors & (dist < SEPARATION_RADIUS)
        cohesion = np.zeros(2)
        alignment = np.zeros(2)
        separation = np.zeros(2)
        if neighbors.any():
            cohesion = delta[neighbors].mean(axis=0)
            alignment = velocities[neighbors].mean(axis=0)-v
        if close.any():
            separation = (-delta[close]/np.maximum(dist[close,None]**2,0.01)).sum(axis=0)
        avoidance = np.zeros(2)
        for x,y,r in OBSTACLES:
            offset = p-np.array([x,y])
            gap = np.linalg.norm(offset)-r-FISH_RADIUS
            if gap < AVOID_RADIUS:
                avoidance += unit(offset)*max(0,1-gap/AVOID_RADIUS)**2
        wall = np.zeros(2)
        for axis,limit in enumerate((WIDTH,HEIGHT)):
            wall[axis] = max(0,1-p[axis]/8)-max(0,1-(limit-p[axis])/8)
        force = (W_COHESION*cohesion + W_ALIGNMENT*alignment +
                 W_SEPARATION*separation + W_AVOID*avoidance + 1.5*wall)
        nv = v+force*DT
        speed = np.linalg.norm(nv)
        nv = unit(nv if speed>1e-9 else v)*np.clip(speed,MIN_SPEED,MAX_SPEED)
        new_p[i],new_v[i] = safe_move(p,nv)
    positions,velocities = new_p,new_v
    for i,p in enumerate(positions):
        trails[i].append(p.copy())

if __name__ == '__main__':
    fig,ax = plt.subplots(figsize=(11,7))
    ax.set(xlim=(0,WIDTH),ylim=(0,HEIGHT),aspect='equal',title='Boids — симуляция косяка рыб',xlabel='X',ylabel='Y')
    ax.set_facecolor('#103c55')
    for x,y,r in OBSTACLES:
        ax.add_patch(Circle((x,y),r,color='#85786e',ec='#c5b6a5',lw=2))
    fish = ax.quiver(positions[:,0],positions[:,1],velocities[:,0],velocities[:,1],color='#72e5ed',angles='xy',scale_units='xy',scale=0.85,width=0.004,pivot='mid')
    lines = [ax.plot([],[],color='#72e5ed',alpha=0.22,lw=0.7)[0] for _ in range(N)]
    info = ax.text(0.02,0.97,'',transform=ax.transAxes,va='top',color='white')
    def update(frame):
        step()
        fish.set_offsets(positions)
        fish.set_UVC(velocities[:,0],velocities[:,1])
        if SHOW_TRAILS:
            for line,trail in zip(lines,trails):
                a = np.array(trail)
                line.set_data(a[:,0],a[:,1])
        info.set_text(f'Рыб: {N} | Препятствий: {len(OBSTACLES)} | Шаг: {frame+1}')
        return [fish,info,*lines]
    ani = FuncAnimation(fig,update,interval=35,blit=True,cache_frame_data=False)
    plt.tight_layout()
    plt.show()
