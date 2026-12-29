from itertools import product
from random import Random

import pytest

from constant_analysis import ConstantAnalyzer
from egraph import EGraph
from extract import paired_extractions
from graph import Node


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(Node, "count", 0)
    monkeypatch.setattr(ConstantAnalyzer, "memo", {})
    eg = EGraph()

    def add(op, *args, **kwargs):
        node = Node(op, op, list(args), kwargs, False)
        eg.G.add_node(node)
        assert eg.uf.mkset() == node.id
        eg.parent.append({})
        return node

    return eg, add


def test_open_shared_cut_and_keep_repeated_arguments(graph):
    eg, add = graph
    x = add("input")
    y = add("f", x)
    left = add("l", [y, y], axis=0)
    right = add("r", y, bias=(x, 1))
    cut, a, b = next(paired_extractions(left, right, eg))
    assert cut == {x.id}
    assert [n.op for n in a.args[0]] == ["f", "f"]
    assert a.kwargs == {"axis": 0}
    assert b.args[0].op == "f"
    assert b.kwargs["bias"][0].id == x.id
    assert b.kwargs["bias"][1] == 1


def test_change_representative_to_reach_missing_leaf(graph):
    eg, add = graph
    x, y = add("input"), add("input")
    left = add("l", x, y)
    right = add("r", x)
    for _ in range(20):
        eg.merge(right.id, add("same_support", x).id)
    eg.merge(right.id, add("both", x, y).id)
    assert not list(paired_extractions(left, right, eg, limit=1))
    cut, _, b = next(paired_extractions(left, right, eg, limit=3))
    assert cut == {x.id, y.id}
    assert b.op == "both"


def test_cycle_and_disjoint_inputs(graph):
    eg, add = graph
    x, y = add("input"), add("input")
    left, right = add("l", x), add("r", y)
    eg.merge(left.id, add("cycle", add("inner", left)).id)
    assert not list(paired_extractions(left, right, eg))
    eg.merge(x.id, y.id)
    cut, a, b = next(paired_extractions(left, right, eg))
    assert cut == {eg.find(x.id)}
    assert (a.op, b.op) == ("l", "r")


def test_constant_and_next_candidate(graph):
    eg, add = graph
    x, c = add("input"), add("constant", 2)
    eg.uf.data[c.id] = 7
    left, right = add("l", x, c), add("r", x)
    eg.merge(left.id, add("other", add("inside", x)).id)
    pairs = paired_extractions(left, right, eg)
    cut, a, _ = next(pairs)
    assert cut == {x.id} and a.args[1] == 7
    assert next(pairs)[1].op == "other"


def _size(tree):
    if tree.op == "input":
        return 0
    return 1 + sum(_size(n) for n in tree.args)


def _oracle(eg, left, right, choices):
    """Exhaust every global cut and representative assignment on a tiny DAG."""
    def visit(node, stop, reps):
        r = eg.find(node.id)
        if r in stop:
            return {r}, 0
        op = reps.get(r, node)
        if op.op == "input":
            return set(), float("inf")
        children = [visit(n, stop, reps) for n in op.args]
        return set().union(*(s for s, _ in children)), 1 + sum(c for _, c in children)

    best = float("inf")
    for flags in product((False, True), repeat=len(choices)):
        stop = {r for r, flag in zip(choices, flags) if flag}
        for a, b in product(product(*choices.values()), repeat=2):
            sa, ca = visit(left, stop, dict(zip(choices, a)))
            sb, cb = visit(right, stop, dict(zip(choices, b)))
            if sa == sb:
                best = min(best, ca + cb)
    return best


def test_minimum_against_exhaustive_tiny_dags(graph):
    eg, add = graph
    rng = Random(42)
    for _ in range(100):
        pool = [add("input"), add("input")]
        choices = {n.id: [n] for n in pool}
        for _ in range(2):
            u, v = [add("f", *rng.choices(pool, k=rng.randint(1, 2))) for _ in range(2)]
            eg.merge(u.id, v.id)
            choices[u.id] = [u, v]
            pool.append(u)
        left, right = [add("out", *rng.choices(pool, k=2)) for _ in range(2)]
        expected = _oracle(eg, left, right, choices)
        pair = next(paired_extractions(left, right, eg), None)
        if pair is None:
            assert expected == float("inf")
        else:
            cut, a, b = pair
            assert cut == a.leaves() == b.leaves()
            assert _size(a) + _size(b) == expected


def test_shorter_tree_wins_over_fewer_distinct_operators(graph):
    eg, add = graph
    x = add("input")
    shared = add("g", x)
    repeated = add("repeat", shared, shared, shared)
    chain = add("last", add("middle", shared))
    other = add("r", x)
    eg.merge(repeated.id, chain.id)
    cut, a, b = next(paired_extractions(repeated, other, eg))
    assert cut == {x.id}
    assert a.op == "last"
    assert _size(a) + _size(b) == 4


def test_exponential_unfolding_stops_without_a_partial_rule(graph):
    eg, add = graph
    x = add("input")
    left = x
    for _ in range(30):
        left = add("double", left, left)
    right = add("r", x)
    assert not list(paired_extractions(left, right, eg))


def test_layout_does_not_justify_dropping_a_bounded_slice():
    from rule import AtomPattern, ConstPattern, OpPattern, _skip_problematic_rule

    atom = AtomPattern("a")
    view = OpPattern("view", [atom, ConstPattern((1, 2, -1, 96))], {})

    def sliced(stop):
        index = (ConstPattern(Ellipsis), ConstPattern(slice(None, stop)))
        return OpPattern("__getitem__", [atom, index], {})

    assert _skip_problematic_rule(view, sliced(96))
    assert _skip_problematic_rule(sliced(96), view)
    assert not _skip_problematic_rule(view, sliced(None))
