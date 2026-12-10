"""Tidy rectilinear layout of a radial feeder with uniform bus spacing.

The substation is the root on the left. The column of a bus is its number of lines from the root, so two
connected buses are always one column apart. At every bus the largest downstream part continues straight
on the same row, and the other branches leave upward or downward through an elbow, on the side where they
land closer to the trunk. Branches are packed row by row with their outlines, as in a tidy tree, so
no two buses or lines overlap and the rows are one unit apart.
"""
import networkx as nx
import numpy as np


def tidy_layout(G, root, ref_pos):
    """Return (pos, routes): integer positions {bus: array([col, row])} and the corner points of every line."""
    T = nx.bfs_tree(G, root)
    parent = {c: p for p, c in T.edges()}
    size = {n: 1 for n in T}
    for n in reversed(list(nx.topological_sort(T))):
        for c in T.successors(n):
            size[n] += size[c]
    ref = {k: np.asarray(v, float) for k, v in ref_pos.items()}

    def build(u):
        """Positions relative to u at (0, 0) and the outline {col: [lowest row, highest row]} of its subtree."""
        pos, outline = {u: (0, 0)}, {0: [0, 0]}
        kids = list(T.successors(u))
        if not kids:
            return pos, outline
        heavy = max(kids, key=size.get)
        heading = ref[u] - ref[parent[u]] if u in parent else np.array([1.0, 0.0])
        if not heading.any():
            heading = np.array([1.0, 0.0])

        def offset(sub_out, side):
            """Smallest row offset on one side that keeps the outline of a branch clear of what is placed."""
            k = 1
            while not all(j + 1 not in outline or
                          (lo + side * k > outline[j + 1][1] if side > 0 else hi + side * k < outline[j + 1][0])
                          for j, (lo, hi) in sub_out.items()):
                k += 1
            return side * k

        def attach(sub_pos, sub_out, shift):
            for n, (cx, cy) in sub_pos.items():
                pos[n] = (cx + 1, cy + shift)
            for j, (lo, hi) in sub_out.items():
                cur = outline.get(j + 1)
                outline[j + 1] = [lo + shift, hi + shift] if cur is None else [min(cur[0], lo + shift), max(cur[1], hi + shift)]
            outline[0] = [min(outline[0][0], shift), max(outline[0][1], shift)]   # the vertical run at u

        attach(*build(heavy), 0)
        # Other branches, small ones first, each on the side where it lands closer to the trunk; on a tie,
        # the side where the reference drawing shows it
        for c in sorted((c for c in kids if c != heavy), key=size.get):
            sub_pos, sub_out = build(c)
            up, down = offset(sub_out, 1), offset(sub_out, -1)
            turn = heading[0] * (ref[c] - ref[u])[1] - heading[1] * (ref[c] - ref[u])[0]
            shift = up if up < -down or (up == -down and turn >= 0) else down
            attach(sub_pos, sub_out, shift)
        return pos, outline

    rel, _ = build(root)
    pos = {n: np.array(p, float) for n, p in rel.items()}
    routes = {}
    for p, c in T.edges():
        (x1, y1), (x2, y2) = pos[p], pos[c]
        routes[(p, c)] = [(x1, y1), (x2, y2)] if y1 == y2 else [(x1, y1), (x1, y2), (x2, y2)]
    return pos, routes


# Hand-made grid of the IEEE 34-bus feeder from the TSG figures: every line runs along one axis and connected
# buses are one grid step apart (plot_robust.py, plot_power.py)
GRID_34 = {
    'sourcebus': (-1, 0), '800': (0, 0), '802': (1, 0), '806': (2, 0), '808': (3, 0), '812': (4, 0),
    '814': (5, 0), '814r': (6, 0), '850': (7, 0), '816': (8, 0), '824': (9, 0), '826': (10, 0),
    '810': (3, -1), '818': (8, -1), '820': (7, -1), '822': (6, -1),
    '828': (9, -1), '830': (9, -2), '854': (9, -3), '852': (9, -4), '852r': (9, -5), '832': (9, -6),
    '858': (9, -7), '834': (9, -8), '860': (9, -9), '836': (9, -10), '862': (9, -11), '838': (9, -12),
    '856': (8, -3), '888': (8, -6), '890': (7, -6), '864': (8, -7),
    '842': (8, -8), '844': (7, -8), '846': (6, -8), '848': (5, -8), '840': (8, -10)}
