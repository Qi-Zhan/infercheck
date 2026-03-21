from graph import Node
from constant_analysis import ConstantAnalyzer
from dataclasses import dataclass
from relation import equal
from typing import Any
from egraph import EGraph
from collections import deque
from itertools import islice
import torch
from extract import (
    extract,
    staircase_product,
    ExtractNode,
)

# Full-model equal cases can require several hundred extraction pair attempts
# before the first shared-root cover shows up. Keep the search bounded, but
# avoid cutting off moderately deep same-structure matches too early.
_MAX_RULE_EXTRACTION_PAIRS = 4096

@dataclass
class Pattern:
    def match(self, node, binding, egraph: EGraph):
        raise NotImplementedError("Subclasses should implement this method.")

    def _pformat(self, indent: int = 0) -> list[str]:
        raise NotImplementedError("Subclasses should implement this method.")

    def pprint(self, indent: int = 0) -> None:
        print("\n".join(self._pformat(indent)))


@dataclass
class AtomPattern(Pattern):
    name: str
    shape: tuple[int, ...] | None = None
    dtype: Any = None

    def match(self, node: Node, binding: dict, egraph: EGraph):
        if not isinstance(node, Node):
            return False
        nid = egraph.find(node.id)
        if self.name in binding:
            return nid == binding[self.name]
        else:
            binding[self.name] = nid
            return True

    def __repr__(self):
        return self.name

    def __str__(self):
        return self.name

    def _pformat(self, indent: int = 0) -> list[str]:
        shape_str = f": {self.shape}" if self.shape is not None else ""
        return [" " * indent + f"{self.name}{shape_str}"]

    def eq(self, other, mapping: dict[str, str]):
        if not isinstance(other, AtomPattern):
            return False
        if mapping is not None:
            if self.name in mapping:
                return mapping[self.name] == other.name
            else:
                mapping[self.name] = other.name
                return True
        return self.name == other.name


@dataclass
class ConstPattern(Pattern):
    value: Any

    def match(self, node, binding: dict, egraph: EGraph):
        if self.value is None and node is None:
            return True
        if isinstance(self.value, slice) and isinstance(node, slice):
            return (
                self.value.start == node.start
                and self.value.stop == node.stop
                and self.value.step == node.step
            )
        if isinstance(node, Node) and ConstantAnalyzer.is_constant(node):
            node = egraph.uf.data[egraph.find(node.id)]
        return equal(self.value, node)

    def _pformat(self, indent: int = 0) -> list[str]:
        return [" " * indent + f"Const({self.value})"]

    def eq(self, other, mapping: dict[str, str]):
        if not isinstance(other, ConstPattern):
            return False
        if isinstance(self.value, slice) and isinstance(other.value, slice):
            return (
                self.value.start,
                self.value.stop,
                self.value.step,
            ) == (
                other.value.start,
                other.value.stop,
                other.value.step,
            )
        if isinstance(self.value, tuple) and isinstance(other.value, tuple):
            if len(self.value) != len(other.value):
                return False
            return all(
                ConstPattern(a).eq(ConstPattern(b), mapping)
                for a, b in zip(self.value, other.value)
            )
        if isinstance(self.value, list) and isinstance(other.value, list):
            if len(self.value) != len(other.value):
                return False
            return all(
                ConstPattern(a).eq(ConstPattern(b), mapping)
                for a, b in zip(self.value, other.value)
            )
        if isinstance(self.value, torch.Tensor) or isinstance(other.value, torch.Tensor):
            return equal(self.value, other.value)
        try:
            return self.value == other.value
        except Exception:
            return False

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Const({self.value})"


@dataclass
class WildcardPattern(Pattern):
    def match(self, node, binding: dict, egraph: EGraph):
        return True

    def _pformat(self, indent: int = 0) -> list[str]:
        return [" " * indent + "_"]

    def eq(self, other, mapping: dict[str, str]):
        return isinstance(other, WildcardPattern)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return "_"


@dataclass
class OpPattern(Pattern):
    op: str
    args: list[Pattern]
    kwargs: dict[str, Pattern]
    shape: tuple[int, ...] | None = None
    arg_shapes: list[Any] | None = None
    kwarg_shapes: dict[str, Any] | None = None

    def match(self, node: Node, binding: dict, egraph: EGraph):

        def _match(pattern: list | Pattern, candidate, local_binding) -> bool:
            if isinstance(pattern, (list, tuple)):
                if not isinstance(candidate, (list, tuple)) or len(candidate) != len(
                    pattern
                ):
                    return False
                for p_item, c_item in zip(pattern, candidate):
                    if not _match(p_item, c_item, local_binding):
                        return False
                return True
            if isinstance(pattern, slice):
                if not isinstance(candidate, slice):
                    return False
                if not _match(pattern.start, candidate.start, local_binding):
                    return False
                if not _match(pattern.stop, candidate.stop, local_binding):
                    return False
                if not _match(pattern.step, candidate.step, local_binding):
                    return False
                return True
            if isinstance(pattern, Pattern):
                return pattern.match(candidate, local_binding, egraph)
            return pattern == candidate

        if not isinstance(node, Node):
            return False

        candidates = egraph.nodes_in_eclass(node.id)
        for candidate in candidates:
            if candidate.op != self.op:
                continue
            candidate_binding = binding.copy()
            if not _match(self.args, candidate.args, candidate_binding):
                continue
            kwargs_match = True
            for key, pattern_value in self.kwargs.items():
                if key not in candidate.kwargs or not _match(
                    pattern_value, candidate.kwargs[key], candidate_binding
                ):
                    kwargs_match = False
                    break
            if not kwargs_match:
                continue
            binding.clear()
            binding.update(candidate_binding)
            return True
        return False

    def _pformat(self, indent: int = 0) -> list[str]:
        shape_str = f": {self.shape}" if self.shape is not None else ""
        header = " " * indent + f"{self.op}{shape_str}"
        lines = [header]
        child_indent = indent + 2
        for arg in self.args:
            if isinstance(arg, Pattern):
                lines.extend(arg._pformat(child_indent))
            elif isinstance(arg, (list, tuple)):
                lines.append(" " * child_indent + "[")
                for item in arg:
                    if isinstance(item, Pattern):
                        lines.extend(item._pformat(child_indent + 2))
                    else:
                        lines.append(" " * (child_indent + 2) + repr(item))
                lines.append(" " * child_indent + "]")
            else:
                lines.append(" " * child_indent + repr(arg))
        for key, val in (self.kwargs or {}).items():
            if isinstance(val, Pattern):
                kv_lines = val._pformat(child_indent)
                kv_lines[0] = " " * child_indent + f"{key}=" + kv_lines[0].lstrip()
                lines.extend(kv_lines)
            else:
                lines.append(" " * child_indent + f"{key}={val!r}")
        return lines

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        args_str = ", ".join(str(arg) for arg in self.args)
        kwargs_items = []
        if self.kwargs:
            kwargs_items = [f"{k}={v}" for k, v in self.kwargs.items()]
        parts = ", ".join([p for p in (args_str, ", ".join(kwargs_items)) if p])
        return f"{self.op}({parts})"

    def eq(self, other, mapping: dict[str, str] = None):
        def _eq_recursive(p1, p2, mapping):
            if isinstance(p1, (list, tuple)) and isinstance(p2, (list, tuple)):
                if len(p1) != len(p2):
                    return False
                for item1, item2 in zip(p1, p2):
                    if not _eq_recursive(item1, item2, mapping):
                        return False
                return True
            elif isinstance(p1, Pattern) and isinstance(p2, Pattern):
                return p1.eq(p2, mapping)
            else:
                return False

        if not isinstance(other, OpPattern):
            return False
        if self.op != other.op:
            return False
        if len(self.args) != len(other.args):
            return False
        for a1, a2 in zip(self.args, other.args):
            if not _eq_recursive(a1, a2, mapping):
                return False
        self_kwargs = self.kwargs or {}
        other_kwargs = other.kwargs or {}
        if self_kwargs.keys() != other_kwargs.keys():
            return False
        for key in self_kwargs.keys():
            if not _eq_recursive(self_kwargs[key], other_kwargs[key], mapping):
                return False
        return True


def _iter_pattern_children(pattern: Pattern):
    if not isinstance(pattern, OpPattern):
        return
    for arg in pattern.args:
        if isinstance(arg, Pattern):
            yield arg
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                if isinstance(item, Pattern):
                    yield item
    for value in pattern.kwargs.values():
        if isinstance(value, Pattern):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, Pattern):
                    yield item


def _collect_input_shapes(pattern: Pattern) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    if isinstance(pattern, AtomPattern):
        if pattern.shape is not None:
            shapes[pattern.name] = pattern.shape
        return shapes
    if isinstance(pattern, OpPattern):
        for child in _iter_pattern_children(pattern):
            for name, shape in _collect_input_shapes(child).items():
                if name in shapes and shapes[name] != shape:
                    raise ValueError(
                        f"Conflicting shapes for atom {name}: {shapes[name]} vs {shape}"
                    )
                shapes[name] = shape
    return shapes


def _collect_input_dtypes(pattern: Pattern) -> dict[str, Any]:
    dtypes: dict[str, Any] = {}
    if isinstance(pattern, AtomPattern):
        if pattern.dtype is not None:
            dtypes[pattern.name] = pattern.dtype
        return dtypes
    if isinstance(pattern, OpPattern):
        for child in _iter_pattern_children(pattern):
            for name, dtype in _collect_input_dtypes(child).items():
                if name in dtypes and dtypes[name] != dtype:
                    raise ValueError(
                        f"Conflicting dtypes for atom {name}: {dtypes[name]} vs {dtype}"
                    )
                dtypes[name] = dtype
    return dtypes

def _infer_rule_input_shapes(
    lhs: Pattern,
    rhs: Pattern,
) -> dict[str, tuple[int, ...]]:
    collected = _collect_input_shapes(lhs) | _collect_input_shapes(rhs)
    return collected


def _patterns_same(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, Pattern) and isinstance(rhs, Pattern):
        return lhs.eq(rhs, {})
    if isinstance(lhs, (list, tuple)) and isinstance(rhs, (list, tuple)):
        if len(lhs) != len(rhs):
            return False
        return all(_patterns_same(l_item, r_item) for l_item, r_item in zip(lhs, rhs))
    return lhs == rhs


def _is_identity_getitem_pattern(pattern: Pattern) -> bool:
    if not isinstance(pattern, OpPattern) or pattern.op != "__getitem__":
        return False
    if len(pattern.args) != 2:
        return False
    index = pattern.args[1]
    if isinstance(index, ConstPattern):
        # Rank-lowering / element extraction is never safe to erase.
        if isinstance(index.value, int):
            return True
        return False
    if not isinstance(index, (list, tuple)):
        return False
    if len(index) != 2:
        return False
    first, second = index
    if not (
        isinstance(first, ConstPattern)
        and first.value is Ellipsis
        and isinstance(second, ConstPattern)
        and isinstance(second.value, slice)
    ):
        return False
    slc = second.value
    # Only the exact identity tail slice [..., :] is harmless.
    return not (slc.start is None and slc.stop is None and slc.step is None)


def _peel_layout_wrappers(pattern: Pattern) -> Pattern:
    current = pattern
    while (
        isinstance(current, OpPattern)
        and current.op in {"contiguous", "reshape", "view"}
        and current.args
        and isinstance(current.args[0], Pattern)
    ):
        current = current.args[0]
    return current


def _wrapped_non_atom_cores_match(lhs: Pattern, rhs: Pattern) -> bool:
    lhs_core = _peel_layout_wrappers(lhs)
    rhs_core = _peel_layout_wrappers(rhs)
    if lhs_core is lhs and rhs_core is rhs:
        return False
    if isinstance(lhs_core, AtomPattern) or isinstance(rhs_core, AtomPattern):
        return False
    return _patterns_same(lhs_core, rhs_core)


def _linear_signature(pattern: Pattern) -> tuple[Pattern, Pattern | None, Pattern | None] | None:
    if not isinstance(pattern, OpPattern) or pattern.op != "torch._C._nn.linear":
        return None
    if len(pattern.args) != 3:
        return None
    return pattern.args[0], pattern.args[1], pattern.args[2]


def _is_linear_non_atom_layout_elision_rule(lhs: Pattern, rhs: Pattern) -> bool:
    lhs_sig = _linear_signature(lhs)
    rhs_sig = _linear_signature(rhs)
    if lhs_sig is None or rhs_sig is None:
        return False
    lhs_input, lhs_weight, lhs_bias = lhs_sig
    rhs_input, rhs_weight, rhs_bias = rhs_sig
    if not (_patterns_same(lhs_weight, rhs_weight) and _patterns_same(lhs_bias, rhs_bias)):
        return False
    return _wrapped_non_atom_cores_match(lhs_input, rhs_input)


def _skip_problematic_rule(lhs: Pattern, rhs: Pattern) -> bool:
    if isinstance(lhs, AtomPattern) and _is_identity_getitem_pattern(rhs):
        return True
    if isinstance(rhs, AtomPattern) and _is_identity_getitem_pattern(lhs):
        return True
    if _wrapped_non_atom_cores_match(lhs, rhs):
        return True
    if _is_linear_non_atom_layout_elision_rule(lhs, rhs):
        return True
    return False


_ATTENTION_OPS = {
    "torch.ops.vllm.unified_attention_with_output",
    "torch._C._nn.scaled_dot_product_attention",
    "torch.nn.functional.scaled_dot_product_attention",
}


def _is_attention_core(pattern: Pattern) -> bool:
    core = _peel_layout_wrappers(pattern)
    if not isinstance(core, OpPattern):
        return False
    if core.op in _ATTENTION_OPS:
        return True
    if not (
        core.op in {"transpose", "torch.transpose"}
        and core.args
        and isinstance(core.args[0], Pattern)
    ):
        return False
    inner = _peel_layout_wrappers(core.args[0])
    return isinstance(inner, OpPattern) and inner.op in _ATTENTION_OPS


def _rule_needs_attention_first_candidate(rule) -> bool:
    return _is_attention_core(rule.lhs) or _is_attention_core(rule.rhs)


class Rule:
    def __init__(
        self,
        lhs: Pattern,
        rhs: Pattern,
    ):
        self.lhs = lhs
        self.rhs = rhs
        self.validation_strength = "unvalidated"
        self.validation_method = None
        self.validation_reason = None
        self.input_shapes = _infer_rule_input_shapes(lhs, rhs)
        self.input_dtypes = _collect_input_dtypes(lhs) | _collect_input_dtypes(rhs)

    def match_nodes(self, node1: Node, node2: Node, egraph: EGraph) -> bool:

        def _match_nodes(self, node1: Node, node2: Node, egraph: EGraph) -> bool:
            subst1: dict = {}
            subst2: dict = {}
            if not self.lhs.match(node1, subst1, egraph):
                return False
            if not self.rhs.match(node2, subst2, egraph):
                return False
            return subst1 == subst2

        return _match_nodes(self, node1, node2, egraph) or _match_nodes(
            self, node2, node1, egraph
        )

    def match(self, egraph: EGraph) -> list[tuple[Node, Node]]:
        matches: list[tuple[Node, Node]] = []
        assert isinstance(self.lhs, (OpPattern, AtomPattern))
        assert isinstance(self.rhs, (OpPattern, AtomPattern))

        # Build substitution -> nodes maps for lhs and rhs
        lhs_nodes_by_subst: dict[frozenset, list[Node]] = {}
        rhs_nodes_by_subst: dict[frozenset, list[Node]] = {}
        G = egraph.G

        lhs_candidates = (
            G.op2nodes.get(self.lhs.op, [])
            if isinstance(self.lhs, OpPattern)
            else G.nodes
        )

        rhs_candidates = (
            G.op2nodes.get(self.rhs.op, [])
            if isinstance(self.rhs, OpPattern)
            else G.nodes
        )

        for node in lhs_candidates:
            subst: dict = {}
            if self.lhs.match(node, subst, egraph):
                key = frozenset(subst.items())
                lhs_nodes_by_subst.setdefault(key, []).append(node)

        for node in rhs_candidates:
            subst: dict = {}
            if self.rhs.match(node, subst, egraph):
                key = frozenset(subst.items())
                rhs_nodes_by_subst.setdefault(key, []).append(node)

        # For any substitution present on both sides, emit all node pairs
        common_substs = set(lhs_nodes_by_subst.keys()) & set(rhs_nodes_by_subst.keys())
        for key in common_substs:
            for ln in lhs_nodes_by_subst[key]:
                for rn in rhs_nodes_by_subst[key]:
                    if egraph.find(ln.id) != egraph.find(rn.id):
                        matches.append((ln, rn))
        return matches

    def __str__(self):
        return f"{self.lhs} <-> {self.rhs}"

    def __eq__(self, other):
        if not isinstance(other, Rule):
            return False
        mapping = {}
        return self.lhs.eq(other.lhs, mapping) and self.rhs.eq(other.rhs, mapping)

    def pprint(self) -> None:
        lines = ["Rule:"]
        lines.append("  LHS:")
        for line in self.lhs._pformat(indent=4):
            lines.append(line)
        lines.append("  RHS:")
        for line in self.rhs._pformat(indent=4):
            lines.append(line)
        print("\n".join(lines))


import torch


def build_pattern(node: ExtractNode, eg: EGraph, root_map: dict[int, str]) -> Pattern:
    def _extract_enode_shape(value) -> Any:
        if isinstance(value, ExtractNode):
            enode = eg.G.id2node[value.id]
            if enode.type is None:
                return None
            return enode.type.shape
        elif isinstance(value, (list, tuple)):
            if isinstance(value, torch.Size):
                return tuple(_extract_enode_shape(item) for item in value)
            return value.__class__([_extract_enode_shape(item) for item in value])
        return None

    def _extract_enode_dtype(value) -> Any:
        if isinstance(value, ExtractNode):
            enode = eg.G.id2node[value.id]
            if enode.type is None:
                return None
            return getattr(enode.type, "dtype", None)
        elif isinstance(value, (list, tuple)):
            if isinstance(value, torch.Size):
                return tuple(_extract_enode_dtype(item) for item in value)
            return value.__class__([_extract_enode_dtype(item) for item in value])
        return None

    if isinstance(node, torch.Size):
        return ConstPattern(value=tuple(node))
    elif isinstance(node, (tuple, list)):
        return node.__class__(
            [
                (
                    build_pattern(n, eg, root_map)
                    if isinstance(n, ExtractNode)
                    else ConstPattern(n)
                )
                for n in node
            ]
        )
    elif isinstance(node, ExtractNode):
        shape = eg.G.id2node[node.id].type.shape
        dtype = getattr(eg.G.id2node[node.id].type, "dtype", None)
        nid = eg.find(node.id)
        if nid in root_map:
            return AtomPattern(name=root_map[nid], shape=shape, dtype=dtype)
        assert node.op != "input"
        args_pattern = [build_pattern(arg, eg, root_map) for arg in node.args]
        kwargs_patterns = {
            key: build_pattern(value, eg, root_map)
            for key, value in node.kwargs.items()
        }
        arg_shapes = [_extract_enode_shape(arg) for arg in node.args]
        kwarg_shapes = {
            key: _extract_enode_shape(value) for key, value in node.kwargs.items()
        }
        return OpPattern(
            op=node.op,
            args=args_pattern,
            kwargs=kwargs_patterns,
            shape=shape,
            arg_shapes=arg_shapes,
            kwarg_shapes=kwarg_shapes,
        )
    else:
        # we do not care about strings such as "transformer.h.0.attn.attn"
        if isinstance(node, str):
            return WildcardPattern()
        else:
            return ConstPattern(value=node)


class Wudi(Rule):
    def __init__(self):
        pass

    def __str__(self):
        return "🈚️"

    def __eq__(self, other):
        return False

    def match_nodes(self, node1: Node, node2: Node, egraph: EGraph) -> bool:
        return False

    def match(self, egraph):
        return []


def _reachable_eclasses(node: Node, egraph: EGraph) -> set[int]:
    """BFS from *node* collecting all reachable e-class roots (non-constant)."""
    visited: set[int] = set()
    queue: deque[Node] = deque()
    queue.append(node)

    while queue:
        n = queue.popleft()
        if not isinstance(n, Node):
            continue
        root = egraph.find(n.id)
        if root in visited:
            continue
        if ConstantAnalyzer.is_constant(n):
            continue
        visited.add(root)
        # Traverse all children of every node in this e-class
        for member_node in egraph.nodes_in_eclass(root):
            if member_node.op == "input":
                continue
            for arg in member_node.args:
                if isinstance(arg, Node):
                    queue.append(arg)
                elif isinstance(arg, (list, tuple)):
                    for item in arg:
                        if isinstance(item, Node):
                            queue.append(item)
            for v in member_node.kwargs.values():
                if isinstance(v, Node):
                    queue.append(v)
                elif isinstance(v, (list, tuple)):
                    for item in v:
                        if isinstance(item, Node):
                            queue.append(item)
    return visited


def _pattern_size(pattern: Pattern) -> int:
    if isinstance(pattern, (AtomPattern, ConstPattern, WildcardPattern)):
        return 1
    if isinstance(pattern, OpPattern):
        return 1 + sum(_pattern_value_size(arg) for arg in pattern.args) + sum(
            _pattern_value_size(value) for value in pattern.kwargs.values()
        )
    return 1


def _pattern_value_size(value) -> int:
    if isinstance(value, Pattern):
        return _pattern_size(value)
    if isinstance(value, (list, tuple)):
        return sum(_pattern_value_size(item) for item in value)
    return 1


def _candidate_rule_score(rule: Rule, root_set: set[int]) -> tuple[int, int, int, int]:
    lhs_size = _pattern_size(rule.lhs)
    rhs_size = _pattern_size(rule.rhs)
    return (
        -len(root_set),
        lhs_size + rhs_size,
        max(lhs_size, rhs_size),
        min(lhs_size, rhs_size),
    )


def learn_from_match(node1: Node, node2: Node, egraph: EGraph, gs: list) -> Rule | None:
    """Learn rules from equivalent nodes to simplify future comparisons."""

    assert egraph.find(node1.id) != egraph.find(node2.id)
    common = _reachable_eclasses(node1, egraph) & _reachable_eclasses(node2, egraph)
    node1_cover = extract(node1, egraph, common=common)
    node2_cover = extract(node2, egraph, common=common)
    best_rule = None
    best_score = None
    try:
        for _, (n1, n2) in enumerate(
            islice(staircase_product(node1_cover, node2_cover), _MAX_RULE_EXTRACTION_PAIRS)
        ):
            # find common extraction
            if n1[0] == n2[0]:
                root_set = n1[0]
                root_map = {rid: chr(ord("a") + i) for i, rid in enumerate(sorted(root_set))}
                pattern1 = build_pattern(n1[1], egraph, root_map)
                pattern2 = build_pattern(n2[1], egraph, root_map)
                try:
                    if len(str(pattern1)) < len(str(pattern2)):
                        rule = Rule(pattern2, pattern1)
                    else:
                        rule = Rule(pattern1, pattern2)
                except ValueError:
                    continue
                if _skip_problematic_rule(rule.lhs, rule.rhs):
                    continue
                if _rule_needs_attention_first_candidate(rule):
                    return rule
                score = _candidate_rule_score(rule, root_set)
                if best_score is None or score > best_score:
                    best_rule = rule
                    best_score = score
    except RecursionError:
        return None
    return best_rule
def make_linear_rule(bias: str, weight: str, matrix: str) -> Rule:
    transpose = OpPattern(
        op="torch.transpose",
        args=[AtomPattern(matrix), ConstPattern(0), ConstPattern(1)],
        kwargs={},
    )
    lhs = OpPattern(
        op="torch.addmm",
        args=[AtomPattern(bias), AtomPattern(weight), transpose],
        kwargs={},
    )
    rhs = OpPattern(
        op="torch._C._nn.linear",
        args=[AtomPattern(weight), AtomPattern(matrix), AtomPattern(bias)],
        kwargs={},
    )
    return Rule(lhs, rhs)


def make_identity_wrapper_rule(op: str, atom: str = "a") -> Rule:
    lhs = OpPattern(
        op=op,
        args=[AtomPattern(atom)],
        kwargs={},
    )
    rhs = AtomPattern(atom)
    rule = Rule(lhs, rhs)
    rule.validation_strength = "verified"
    rule.validation_method = "builtin"
    rule.validation_reason = "builtin_identity"
    return rule


def make_get_data_mul_rule() -> Rule:
    lhs = OpPattern(
        op="Mult",
        args=[
            AtomPattern("a"),
            OpPattern(
                op="torch._C._autograd._get_data_attr",
                args=[AtomPattern("b")],
                kwargs={},
            ),
        ],
        kwargs={},
    )
    rhs = OpPattern(
        op="Mult",
        args=[AtomPattern("b"), AtomPattern("a")],
        kwargs={},
    )
    rule = Rule(lhs, rhs)
    rule.validation_strength = "verified"
    rule.validation_method = "builtin"
    rule.validation_reason = "builtin_get_data_mul"
    return rule


def make_commutative_rule(op: str) -> Rule:
    lhs = OpPattern(
        op=op,
        args=[AtomPattern("a"), AtomPattern("b")],
        kwargs={},
    )
    rhs = OpPattern(
        op=op,
        args=[AtomPattern("b"), AtomPattern("a")],
        kwargs={},
    )
    rule = Rule(lhs, rhs)
    rule.validation_strength = "verified"
    rule.validation_method = "builtin"
    rule.validation_reason = "builtin_commutative"
    return rule


def builtin_rules() -> list[Rule]:
    return [
        make_identity_wrapper_rule("torch._C._autograd._get_data_attr"),
        make_get_data_mul_rule(),
        make_commutative_rule("Mult"),
    ]


def test_rule_equivalence_permutations():
    rule_175 = make_linear_rule(bias="c", weight="a", matrix="b")
    rule_176 = make_linear_rule(bias="b", weight="a", matrix="c")
    rule_177 = make_linear_rule(bias="b", weight="c", matrix="a")

    assert rule_175 == rule_176
    assert rule_175 == rule_177
    assert rule_176 == rule_177
    # symmetry check
    assert rule_176 == rule_175


def test_rule_not_equivalent_with_different_transpose():
    base_rule = make_linear_rule(bias="c", weight="a", matrix="b")
    swapped_transpose = OpPattern(
        op="torch.transpose",
        args=[AtomPattern("b"), ConstPattern(1), ConstPattern(0)],
        kwargs={},
    )
    different_rule = Rule(
        lhs=OpPattern(
            op="torch.addmm",
            args=[AtomPattern("c"), AtomPattern("a"), swapped_transpose],
            kwargs={},
        ),
        rhs=OpPattern(
            op="torch._C._nn.linear",
            args=[AtomPattern("a"), AtomPattern("b"), AtomPattern("c")],
            kwargs={},
        ),
    )

    assert base_rule != different_rule


if __name__ == "__main__":
    rules = []
    egraph = EGraph()
    node_a = Node("a", "input", [], {}, False)
    node_b = Node("b", "input", [], {}, False)
    node_c = Node("c", "add", [node_a, node_b], {}, False)
    node_d = Node("d", "add", [node_b, node_a], {}, False)
    egraph.add(node_a, initialize_parent=False)
    egraph.add(node_b, initialize_parent=False)
    egraph.add(node_c, initialize_parent=False)
    egraph.add(node_d, initialize_parent=False)
    rule = learn_from_match(node_c, node_d, egraph, [])
    assert rule is not None
    print(rule)

    # mm(a.T, b) = linear(c, d) where a = c, b = d
    node_a = Node("a", "input", [], {}, False)
    node_b = Node("b", "input", [], {}, False)
    node_c = Node("c", "input", [], {}, False)
    node_d = Node("d", "input", [], {}, False)
    node_e = Node("e", "transpose", [node_a], {}, False)
    node_f = Node("f", "linear", [node_e, node_b], {}, False)
    node_g = Node("g", "matmul", [node_c, node_d], {}, False)
    egraph.add(node_a, initialize_parent=False)
    egraph.add(node_b, initialize_parent=False)
    egraph.add(node_c, initialize_parent=False)
    egraph.add(node_d, initialize_parent=False)
    egraph.add(node_e, initialize_parent=False)
    egraph.add(node_f, initialize_parent=False)
    egraph.add(node_g, initialize_parent=False)
    egraph.merge(node_a.id, node_c.id)  # a = c
    egraph.merge(node_b.id, node_d.id)  # b = d
    rule = learn_from_match(node_f, node_g, egraph, [])
    assert rule is not None
    print(rule)

    node_a = Node("a", "input", [], {}, False)
    node_b = Node("b", "input", [], {}, False)
    node_c = Node("c", "input", [], {}, False)
    node_transpose = Node("transpose", "transpose", [node_b], {}, False)
    node_d = Node("d", "torch.addmm", [node_b, node_a, node_c], {}, False)
    node_e = Node("e", "linear", [node_a, node_c, node_transpose], {}, False)
    egraph.add(node_a, initialize_parent=False)
    egraph.add(node_b, initialize_parent=False)
    egraph.add(node_c, initialize_parent=False)
    egraph.add(node_transpose, initialize_parent=False)
    egraph.add(node_d, initialize_parent=False)
    egraph.add(node_e, initialize_parent=False)
    rule = learn_from_match(node_d, node_e, egraph, [])
    assert rule is not None
    print(rule)
    test_rule_equivalence_permutations()
    test_rule_not_equivalent_with_different_transpose()
