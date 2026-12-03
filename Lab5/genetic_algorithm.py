import math
import random
import csv
from pathlib import Path
import argparse

L = 4
SEED = 11
EXPERIMENTS = [(4,.8,.05,30),(4,.4,.01,30),(4,.9,.15,30),(20,.8,.05,30)]

def fitness(b):
    x = b / 15
    return x*math.sin(6*math.pi*x)+.5*math.cos(4*math.pi*x)+1

OPT = max(range(16), key=fitness)

def run(n, pc, pm, g, seed, log):
    if not (2 <= n <= 20 and 0 <= pc <= 1 and 0 <= pm <= 1 and g >= 30):
        raise ValueError('N: 2–20; pc, pm: 0–1; G: >=30')
    rng = random.Random(seed)
    pop = [rng.randrange(16) for _ in range(n)]
    rows, stats = [], []
    best = None
    first = None
    for gen in range(1,g+1):
        scores = [fitness(b) for b in pop]
        log(f'\nПоколение {gen}\nПопуляция:')
        for i,b in enumerate(pop,1):
            row = (gen,i,f'{b:04b}',b,b/15,fitness(b))
            rows.append(row)
            log(f'{i}. {b:04b} | b={b} | x={b/15:.6f} | fitness={fitness(b):.6f}')
        current = max(pop,key=fitness)
        if best is None or fitness(current)>fitness(best): best=current
        if first is None and abs(fitness(best)-fitness(OPT))<1e-12: first=gen
        stats.append((gen,min(scores),sum(scores)/n,max(scores),current/15,best/15,fitness(best)))
        log(f'Статистика: min={min(scores):.6f}, mean={sum(scores)/n:.6f}, max={max(scores):.6f}')
        if gen==g:
            log('Останов: достигнуто заданное число поколений.'); break
        log('Селекция: турнир из двух случайных особей, выбирается лучшая. Кроссовер смешивает гены; мутация поддерживает разнообразие.')
        new=[]
        while len(new)<n:
            def select(): return max(rng.sample(range(n),2),key=lambda i:scores[i])
            a,b=select(),select()
            p,q=f'{pop[a]:04b}',f'{pop[b]:04b}'
            log(f'Родители: №{a+1} ({p}), №{b+1} ({q})')
            if rng.random()<pc:
                k=rng.randint(1,L-1)
                p,q=p[:k]+q[k:],q[:k]+p[k:]
                log(f'Кроссовер: да, точка {k}; потомки {p}, {q}')
            else: log(f'Кроссовер: нет; потомки {p}, {q}')
            for child in (p,q):
                if len(new)==n: break
                bits=list(child); changed=False
                for j in range(L):
                    if rng.random()<pm:
                        old=bits[j]; bits[j]='1' if old=='0' else '0'; changed=True
                        log(f'Мутация в особи №{len(new)+1}, бит {j+1}: {old} -> {bits[j]}')
                if not changed: log(f'Особь №{len(new)+1}: без мутации')
                new.append(int(''.join(bits),2))
        pop=new
    log(f'Лучшая хромосома: {best:04b}; x*={best/15:.6f}; f(x*)={fitness(best):.6f}; первое достижение дискретного оптимума: {first}')
    return rows,stats,best,first

def main():
    parser=argparse.ArgumentParser(description='Генетический алгоритм, вариант 1')
    parser.add_argument('--custom',action='store_true',help='Ручной ввод параметров')
    parser.add_argument('--no-show',action='store_true',help='Сохранить график без открытия окна')
    args=parser.parse_args()
    experiments=list(EXPERIMENTS)
    if args.custom:
        experiments.append((int(input('N (2–20): ')),float(input('pc: ')),float(input('pm: ')),int(input('G (>=30): '))))
    import matplotlib.pyplot as plt
    out=Path(__file__).resolve().parent/'ga_results'; out.mkdir(exist_ok=True)
    fig,axes=plt.subplots(len(experiments),1,figsize=(10,3*len(experiments)),squeeze=False)
    summary=[]
    for i,(n,pc,pm,g) in enumerate(experiments,1):
        with (out/f'exp_{i}_log.txt').open('w',encoding='utf-8') as f:
            def log(s): print(s); print(s,file=f)
            log(f'Эксперимент {i}: N={n}, L=4, pc={pc}, pm={pm}, G={g}, seed={SEED}')
            rows,stats,best,first=run(n,pc,pm,g,SEED,log)
        for name,header,data in [('evolution',['generation','individual','chromosome','decimal','x','fitness'],rows),('statistics',['generation','min','mean','max','x_generation_best','x_best_so_far','best_so_far'],stats)]:
            with (out/f'exp_{i}_{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f,delimiter=';'); w.writerow(header); w.writerows(data)
        ax=axes[i-1,0]; ax.plot([s[0] for s in stats],[s[3] for s in stats],label='Максимум поколения'); ax.plot([s[0] for s in stats],[s[6] for s in stats], '--',label='Лучший за всё время'); ax.axhline(fitness(OPT),linestyle=':',label='Дискретный оптимум'); ax.set(title=f'Эксперимент {i}: N={n}, pc={pc}, pm={pm}',xlabel='Поколение',ylabel='Fitness'); ax.legend(); ax.grid(alpha=.25)
        summary.append((i,n,pc,pm,g,f'{best:04b}',best/15,fitness(best),first if first is not None else 'не достигнут'))
    header=['experiment','N','pc','pm','G','chromosome','x','fitness','first_optimum_generation']
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';'); w.writerow(header); w.writerows(summary)
    print('\nИТОГИ:',header)
    for row in summary: print(*row,sep=' | ')
    print(f'Точный максимум среди 16 кодируемых точек: {OPT:04b}, x={OPT/15:.6f}, f={fitness(OPT):.6f}')
    fig.tight_layout(); fig.savefig(out/'fitness.png',dpi=150)
    print('Результаты:',out)
    if not args.no_show: plt.show()
    plt.close(fig)

if __name__=='__main__': main()
