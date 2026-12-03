import random
from time import perf_counter_ns
from statistics import median
import matplotlib.pyplot as plt

DEPTH = 7
WIDTH = 3
SEED = 42
REPEATS = 30


def build_tree(depth, rng):
    if depth == 0:
        return rng.randint(-100, 100)
    return tuple(build_tree(depth - 1, rng) for _ in range(WIDTH))


def minimax(node, maximizing, stats):
    stats['nodes'] += 1
    if isinstance(node, int):
        stats['leaves'] += 1
        return node
    values = [minimax(child, not maximizing, stats) for child in node]
    return max(values) if maximizing else min(values)


def alpha_beta(node, maximizing, stats, alpha=-float('inf'), beta=float('inf'), reverse=False):
    stats['nodes'] += 1
    if isinstance(node, int):
        stats['leaves'] += 1
        return node
    value = -float('inf') if maximizing else float('inf')
    children = node[::-1] if reverse else node
    for i, child in enumerate(children):
        result = alpha_beta(child, not maximizing, stats, alpha, beta, reverse)
        if maximizing:
            value = max(value, result)
            alpha = max(alpha, value)
        else:
            value = min(value, result)
            beta = min(beta, value)
        if alpha >= beta and i < len(children) - 1:
            stats['cutoffs'] += 1
            break
    return value


def compare(tree):
    methods = [
        ('Minimax', lambda s: minimax(tree, True, s)),
        ('Alpha-beta', lambda s: alpha_beta(tree, True, s)),
        ('Alpha-beta reverse', lambda s: alpha_beta(tree, True, s, reverse=True)),
    ]
    results = []
    for name, method in methods:
        times = []
        for _ in range(REPEATS):
            stats = dict(nodes=0, leaves=0, cutoffs=0)
            start = perf_counter_ns()
            value = method(stats)
            times.append((perf_counter_ns() - start) / 1e6)
        results.append(dict(name=name, value=value, ms=median(times), **stats))
    assert len({r['value'] for r in results}) == 1
    return results


def main():
    tree = build_tree(DEPTH, random.Random(SEED))
    results = compare(tree)
    total = sum(WIDTH ** d for d in range(DEPTH + 1))
    print(f'Depth: {DEPTH}; width: {WIDTH}; total nodes: {total}')
    print(f"{'Algorithm':22} {'Value':>6} {'Nodes':>7} {'Leaves':>7} {'Cuts':>6} {'ms':>9} {'Saved %':>9}")
    for r in results:
        saved = 100 * (1 - r['nodes'] / total)
        print(f"{r['name']:22} {r['value']:6} {r['nodes']:7} {r['leaves']:7} {r['cutoffs']:6} {r['ms']:9.4f} {saved:9.2f}")
    names = [r['name'] for r in results]
    for key, title, ylabel in [('nodes', 'Visited nodes', 'Nodes'), ('ms', 'Median execution time', 'Milliseconds')]:
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(names, [r[key] for r in results])
        ax.bar_label(bars, fmt='%.3f' if key == 'ms' else '%d', padding=3)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(r[key] for r in results) * 1.18)
        fig.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
