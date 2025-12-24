from graph import Node

import re
import json
import logging
from dataclasses import dataclass
from typing import Optional, Dict, List, Any
from itertools import combinations

logger = logging.getLogger(__name__)


@dataclass
class WeightInfo:
    name: str
    layer: Optional[int]
    block: str  # attn / mlp / embed / ln / unknown
    shape: Optional[list[int, int]]
    role: Optional[str]  # "q", "k", "v", "qkv", ...


@dataclass
class InputRelation:
    kind: str  # eq / merge / transpose
    left: list[Node]
    right: list[Node]
    info: Dict


def parse_layer(name: str) -> Optional[int]:
    m = re.search(r"modules_(\d+)_modules", name)
    return int(m.group(1)) if m else None


def parse_block(name: str) -> str:
    if "self_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    if "embed_tokens" in name:
        return "embed"
    if "layernorm" in name:
        return "layernorm"
    return "unknown"


def infer_role(name: str, block: str) -> Optional[str]:
    if "input_ids" in name:
        return "input_ids"
    if "position_ids" in name:
        return "position_ids"

    if block == "attn":
        if "qkv" in name:
            return "qkv"
        if "q_proj" in name:
            return "q"
        elif "k_proj" in name:
            return "k"
        elif "v_proj" in name:
            return "v"
        elif "o_proj" in name:
            return "o"

    if block == "mlp":
        if "gate_up" in name:
            return "gate_up"
        if "gate" in name:
            return "gate"
        if "up" in name:
            return "up"
    return None


def build_weight_info_from_node(node: Node) -> WeightInfo:
    """Build WeightInfo from a graph `Node`-like object that has `name` and `type`.

    The `type` is expected to have a `.shape` attribute (tuple) when applicable.
    """
    name = node.name
    layer = parse_layer(name)
    block = parse_block(name)
    t = node.type
    shape = t.shape
    role = infer_role(name, block)
    return WeightInfo(name, layer, block, shape, role)


def infer_input_relations(
    nodes_a: list[Node], nodes_b: list[Node]
) -> list[InputRelation]:
    """Discover relations between two lists of Node-like objects using their .name and .type."""

    used_a = set()
    used_b = set()
    relations: list[InputRelation] = []

    # Step 0: same name
    for a_node in nodes_a:
        for b_node in nodes_b:
            a_node_name = (
                a_node.name.replace("model_modules_", "")
                .replace("kwargs_", "")
                .replace("positions", "position_ids")
            )
            b_node_name = (
                b_node.name.replace("model_modules_", "")
                .replace("kwargs_", "")
                .replace("positions", "position_ids")
            )
            if a_node_name == b_node_name:
                # transpose
                if (
                    len(a_node.type.shape) == 2
                    and len(b_node.type.shape) == 2
                    and a_node.type.transpose().shape == b_node.type.shape
                ):
                    relations.append(
                        InputRelation(
                            kind="transpose",
                            left=[a_node],
                            right=[b_node],
                            info={"perm": (1, 0)},
                        )
                    )
                    used_a.add(a_node.id)
                    used_b.add(b_node.id)
                # eq
                elif a_node.type.size() == b_node.type.size():
                    relations.append(
                        InputRelation(kind="eq", left=[a_node], right=[b_node], info={})
                    )
                    used_a.add(a_node.id)
                    used_b.add(b_node.id)
                    continue
                # padding
                else:
                    relations.append(
                        InputRelation(
                            kind="padding",
                            left=[a_node],
                            right=[b_node],
                            info={},
                        )
                    )
                    used_a.add(a_node.id)
                    used_b.add(b_node.id)
                break

    A = [(n, build_weight_info_from_node(n)) for n in nodes_a if n.id not in used_a]
    B = [(n, build_weight_info_from_node(n)) for n in nodes_b if n.id not in used_b]

    # Step 1: eq / transpose based on inferred info
    for a_node, a_info in A:
        if a_node.id in used_a:
            continue
        for b_node, b_info in B:
            if b_node.id in used_b:
                continue

            # transpose
            if (
                a_info.layer == b_info.layer
                and a_info.block == b_info.block
                and a_info.shape
                and b_info.shape
                and len(a_info.shape) == 2
                and len(b_info.shape) == 2
                and a_info.shape == (b_info.shape[1], b_info.shape[0])
            ):
                logger.info(
                    f"Found transpose relation: {a_node.name} <-> {b_node.name}"
                )
                relations.append(
                    InputRelation(
                        kind="transpose",
                        left=[a_node],
                        right=[b_node],
                        info={"perm": (1, 0)},
                    )
                )
                used_a.add(a_node.id)
                used_b.add(b_node.id)
                break

            # eq
            if (
                a_info.layer == b_info.layer
                and a_info.block == b_info.block
                and a_info.shape == b_info.shape
                and a_info.role == b_info.role
            ):
                logger.info(f"Found eq relation: {a_node.name} <-> {b_node.name}")
                relations.append(
                    InputRelation(kind="eq", left=[a_node], right=[b_node], info={})
                )
                used_a.add(a_node.id)
                used_b.add(b_node.id)
                break

    A = [(n, info) for n, info in A if n.id not in used_a]
    B = [(n, info) for n, info in B if n.id not in used_b]

    # Step 2: merge(qkv) (many-to-one)
    for b_node, b_info in B:
        if b_node.id in used_b:
            continue
        if "qkv" != b_info.role:
            continue

        candidates = [
            (n, info)
            for n, info in A
            if n.id not in used_a
            and info.layer == b_info.layer
            and info.block == "attn"
        ]

        for group in combinations(candidates, 3):
            left_nodes = [g[0] for g in group]
            left_infos = [g[1] for g in group]
            roles = {info.role for info in left_infos}
            if roles != {"q", "k", "v"}:
                continue
            # ensure shapes match expected
            out_dim, in_dim = b_info.shape
            ok = True
            for wi in left_infos:
                if wi.shape != (in_dim, in_dim):
                    ok = False
                    break
            if not ok:
                continue

            relations.append(
                InputRelation(
                    kind="merge",
                    left=left_nodes,
                    right=[b_node],
                    info={"axis": 0, "order": ["q", "k", "v"]},
                )
            )
            for n in left_nodes:
                used_a.add(n.id)
            used_b.add(b_node.id)
            break

    A = [(n, info) for n, info in A if n.id not in used_a]
    B = [(n, info) for n, info in B if n.id not in used_b]

    # Step 3: merge(gateup) (many-to-one)
    for b_node, b_info in B:
        if b_node.id in used_b:
            continue
        if "gate_up" != b_info.role:
            continue

        candidates = [
            (n, info)
            for n, info in A
            if n.id not in used_a and info.layer == b_info.layer and info.block == "mlp"
        ]

        for group in combinations(candidates, 2):
            left_nodes = [g[0] for g in group]
            left_infos = [g[1] for g in group]
            roles = {info.role for info in left_infos}
            if roles != {"gate", "up"}:
                continue
            # ensure layers match expected
            if (
                left_infos[0].layer != left_infos[1].layer
                or left_infos[0].layer != b_info.layer
            ):
                continue

            relations.append(
                InputRelation(
                    kind="merge",
                    left=left_nodes,
                    right=[b_node],
                    info={"axis": 0, "order": ["gate", "up"]},
                )
            )
            for n in left_nodes:
                used_a.add(n.id)
            used_b.add(b_node.id)
            break

    A = [(n, info) for n, info in A if n.id not in used_a]
    B = [(n, info) for n, info in B if n.id not in used_b]
    summary_relations(relations, A, B)

    return relations


def summary_relations(relations: List[InputRelation], nodes_a, nodes_b) -> None:
    # find the node do not involved in any relation
    for n, _ in nodes_a:
        logger.warning(f"Unrelated node in A: {n.name}")
    for n, _ in nodes_b:
        logger.warning(f"Unrelated node in B: {n.name}")


def relation_to_dict(r: InputRelation) -> Dict[str, Any]:
    def _to_name(x):
        if isinstance(x, Node):
            return x.name
        return str(x)

    return {
        "kind": r.kind,
        "left": [_to_name(x) for x in r.left],
        "right": [_to_name(x) for x in r.right],
        "info": r.info,
    }


def relation_from_dict(d: Dict[str, Any]) -> InputRelation:
    return InputRelation(
        d["kind"], d.get("left", []), d.get("right", []), d.get("info", {})
    )


def save_relations(path: str, relations: List[InputRelation]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            [relation_to_dict(r) for r in relations], f, ensure_ascii=False, indent=2
        )
