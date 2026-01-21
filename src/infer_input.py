from convert import Converter
from config import setup_logging
from llm import LLMService, build_default_llm_service, LLMRelationResolver
from relation import (
    relate,
    UnRelated,
    Padding,
    Reshape,
    Transpose,
    HF2VLLM,
)

import json
import logging
import re
from dataclasses import dataclass
from dataclasses_json import dataclass_json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import torch

logger = logging.getLogger(__name__)


@dataclass_json
@dataclass
class InputRelation:
    # tuple of operations describing how left transforms to right
    kind: list[
        Union[
            Reshape,
            Transpose,
            Padding,
            HF2VLLM,
        ],
    ]
    left: list[str]
    right: list[str]
    # whether the relation is reversed
    reverse: bool = False


@dataclass
class PossibleRelation:
    left: list[str]
    right: list[str]


def infer_and_dump_relations(
    f_path: str,
    g_path: str,
    f_dict: str,
    g_dict: str,
    output_path: str | Path,
    llm_client: Optional["LLMService"] = None,
    llm_cache_path: str | Path | None = None,
) -> None:
    output = Path(output_path)
    logger.info("Converting graphs: %s vs %s", f_path, g_path)
    left_graph = Converter.convert(f_path)
    right_graph = Converter.convert(g_path)
    # filter s49 like symbolic-inputs
    l_inputs: list[str] = [
        n.name for n in left_graph.inputs if not re.match(r"s\d+", n.name)
    ]
    r_inputs: list[str] = [
        n.name for n in right_graph.inputs if not re.match(r"s\d+", n.name)
    ]
    relations = infer_special_relations(l_inputs, r_inputs)
    resolved_llm_client = llm_client or build_default_llm_service(llm_cache_path)

    f_dict = torch.load(f_dict)
    g_dict = torch.load(g_dict)
    # to cuda
    f_dict = {k: v.to(device="cuda") for k, v in f_dict.items()}
    g_dict = {k: v.to(device="cuda") for k, v in g_dict.items()}
    state_lookup_a, missing_inputs_a = _build_state_lookup(
        f_dict,
        set(l_inputs),
        llm_service=resolved_llm_client,
    )
    state_lookup_b, missing_inputs_b = _build_state_lookup(
        g_dict,
        set(r_inputs),
        llm_service=resolved_llm_client,
    )

    l_inputs = [n for n in l_inputs if n not in missing_inputs_a]
    r_inputs = [n for n in r_inputs if n not in missing_inputs_b]

    possible_relations = infer_possible_relations(
        l_inputs,
        r_inputs,
        llm_client=resolved_llm_client,
        cache_path=llm_cache_path,
    )
    relations += infer_relations(
        possible_relations,
        l_inputs,
        r_inputs,
        state_lookup_a,
        state_lookup_b,
    )
    dump_relations_to_json(
        relations,
        output,
    )
    logger.info("Wrote %d relations to %s", len(relations), output)


def infer_special_relations(
    nodes_a: list[str], nodes_b: list[str]
) -> list[InputRelation]:
    """Infer special relations like input_ids, etc."""
    relations: list[InputRelation] = []
    special_names = ["input_ids", "inputs_embeds_", "position"]
    removed_names = []
    for name in special_names:
        for na in nodes_a:
            if name in na:
                for nb in nodes_b:
                    if name in nb:
                        relations.append(InputRelation(kind=(), left=[na], right=[nb]))
                        removed_names.append((na, nb))
                        break
                else:
                    assert False, f"Missing special node {name} in second graph"
                break
    for na, nb in removed_names:
        nodes_a.remove(na)
        nodes_b.remove(nb)
    return relations


def infer_relations(
    possible_relations: List[PossibleRelation],
    l_inputs: list[str],
    r_inputs: list[str],
    dict_a: dict,
    dict_b: dict,
) -> List[InputRelation]:
    """Obtain final InputRelation list from possible relations by checking actual tensor data and synthetic rules."""
    l_inputs, r_inputs = set(l_inputs), set(r_inputs)
    relations = []
    for prelation in possible_relations:
        assert len(prelation.left) == 1 and len(prelation.right) == 1
        left_name = prelation.left[0]
        right_name = prelation.right[0]
        left_tensor = dict_a[left_name]
        right_tensor = dict_b[right_name]
        # atol/rtol is more strict here since we are comparing actual tensors
        relation_kinds = relate(
            left_tensor, right_tensor, atol=1e-5, rtol=1e-5, is_input=True, max_depth=3
        )
        reverse = False
        if isinstance(relation_kinds, UnRelated):
            relation_kinds = relate(
                right_tensor,
                left_tensor,
                atol=1e-5,
                rtol=1e-5,
                is_input=True,
                max_depth=3,
            )
            reverse = not isinstance(relation_kinds, UnRelated)
        if not isinstance(relation_kinds, UnRelated):
            relations.append(
                InputRelation(
                    kind=relation_kinds,
                    left=[left_name],
                    right=[right_name],
                    reverse=reverse,
                )
            )
            l_inputs.remove(left_name)
            r_inputs.remove(right_name)
    if len(l_inputs) == 0 or len(r_inputs) == 0:
        return relations
    else:
        # TODO: handle remaining inputs with more synthetic rules
        raise NotImplementedError(
            f"Remaining unmatched inputs: \n{l_inputs}\n vs \n{r_inputs}"
        )


def infer_possible_relations(
    names_a: list[str],
    names_b: list[str],
    llm_client: Optional[LLMService] = None,
    cache_path: str | Path | None = None,
) -> List[PossibleRelation]:
    """Use the LLM to propose candidate relations grouped by layer."""

    if not names_a or not names_b:
        return []

    service = llm_client or build_default_llm_service(cache_path)
    resolver = LLMRelationResolver(service)
    names_relation = resolver.resolve(names_a, names_b)
    known_left = set(names_a)
    known_right = set(names_b)
    relations: List[PossibleRelation] = []
    for left_names, right_names in names_relation:
        if not left_names or not right_names:
            continue
        missing_left = [name for name in left_names if name not in known_left]
        missing_right = [name for name in right_names if name not in known_right]
        if missing_left:
            logger.warning(
                "Skipping relation with unknown left names: %s",
                missing_left,
            )
            continue
        if missing_right:
            logger.warning(
                "Skipping relation with unknown right names: %s",
                missing_right,
            )
            continue
        relations.append(PossibleRelation(left=left_names, right=right_names))
    return relations


def _build_state_lookup(
    state_dict: Optional[Dict[str, torch.Tensor]],
    inputs: Set[str],
    llm_service: Optional[LLMService] = None,
) -> Tuple[Dict[str, torch.Tensor], Set[str]]:
    lookup: Dict[str, torch.Tensor] = {}
    unmatched_inputs: Set[str] = set(inputs)
    if not unmatched_inputs:
        return lookup, unmatched_inputs
    if state_dict is None:
        logger.warning(
            "State dict not provided. Missing inputs: %s",
            sorted(unmatched_inputs),
        )
        return lookup, unmatched_inputs
    service = llm_service or build_default_llm_service()
    resolver = LLMRelationResolver(service)
    name_pairs = resolver.resolve(list(state_dict.keys()), sorted(unmatched_inputs))

    for state_keys, input_names in name_pairs:
        if not state_keys or not input_names:
            continue
        assert (
            len(state_keys) == len(input_names) == 1
        ), "only 1:1 mapping possible here"
        input_name = input_names[0]
        state_key = state_keys[0]
        lookup[input_name] = state_dict[state_key]
        unmatched_inputs.remove(input_name)

    if unmatched_inputs:
        logger.warning(
            "LLM state mapping missing %d inputs: %s",
            len(unmatched_inputs),
            sorted(unmatched_inputs),
        )
    return lookup, unmatched_inputs


def load_relations_from_json(path: str | Path) -> List[InputRelation]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        content = handle.read()
    relations = InputRelation.schema(many=True).loads(content)
    return relations


def dump_relations_to_json(
    relations: List[InputRelation],
    path: str | Path,
) -> None:
    path = Path(path)
    payload = InputRelation.schema(many=True).dump(relations)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Infer input relations and dump them to JSON"
    )
    parser.add_argument("f_path", help="Path to the first traced model graph")
    parser.add_argument("g_path", help="Path to the second traced model graph")
    parser.add_argument(
        "f_state", help="Path to the first traced model graph state dict"
    )
    parser.add_argument(
        "g_state", help="Path to the second traced model graph state dict"
    )
    parser.add_argument("output", help="Destination JSON file for inferred relations")
    args = parser.parse_args()

    setup_logging()
    infer_and_dump_relations(
        args.f_path,
        args.g_path,
        args.f_state,
        args.g_state,
        args.output,
    )
