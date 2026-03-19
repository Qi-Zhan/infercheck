import json
import logging
import re
from itertools import permutations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

from dataclasses_json import dataclass_json
from gpu_select import auto_select_visible_gpu


_AUTO_SELECTED_GPU = auto_select_visible_gpu()

from convert import Converter
from config import setup_logging
from llm import LLMService, build_default_llm_service, LLMRelationResolver
from utils import load_any
from relation import (
    relate,
    relates,
    UnRelated,
    Padding,
    Flatten,
    Cast,
    Reshape,
    Transpose,
    HF2VLLM,
    Concat,
)

import torch

logger = logging.getLogger(__name__)

if _AUTO_SELECTED_GPU is not None:
    logger.info("Auto-selected GPU %s via CUDA_VISIBLE_DEVICES", _AUTO_SELECTED_GPU)


@dataclass_json
@dataclass
class InputRelation:
    # tuple of operations describing how left transforms to right
    kind: list[
        Union[
            Flatten,
            Cast,
            Reshape,
            Transpose,
            Padding,
            HF2VLLM,
            Concat,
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

    f_dict = load_any(f_dict)
    g_dict = load_any(g_dict)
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


def infer_and_dump_relations_parallel(
    f_path: str,
    g_paths: list[str],
    f_dict: str,
    g_dicts: list[str],
    output_path: str | Path,
) -> None:
    output = Path(output_path)
    logger.info("Converting graphs: %s vs %s", f_path, g_paths)
    left_graph = Converter.convert(f_path)
    right_graphs = [Converter.convert(g_path) for g_path in g_paths]
    # filter s49 like symbolic-inputs
    l_inputs: list[str] = [
        n.name for n in left_graph.inputs if not re.match(r"s\d+", n.name)
    ]
    r_inputses = []
    for right_graph in right_graphs:
        r_inputs = [n.name for n in right_graph.inputs if not re.match(r"s\d+", n.name)]
        r_inputses.append(r_inputs)
    relations = []
    for idx, r_inputs in enumerate(r_inputses):
        r_inputs_with_idx = [f"{name}_{idx}" for name in r_inputs]
        l_inputs_temp = l_inputs.copy()
        relations_temp = infer_special_relations(l_inputs_temp, r_inputs_with_idx)
        for r in relations_temp:
            for name in r.left:
                assert name in r_inputs
                r_inputs.remove(name)
        relations += relations_temp
    for r in relations:
        for name in r.left:
            if name in l_inputs:
                l_inputs.remove(name)

    f_dict = load_any(f_dict)
    g_dicts = [load_any(g_dict) for g_dict in g_dicts]
    state_lookup_a, missing_inputs_a = _build_state_lookup(
        f_dict,
        set(l_inputs),
    )
    state_lookup_bs = []
    missing_inputs_bs = []
    for g_dict in g_dicts:
        state_lookup_b, missing_inputs_b = _build_state_lookup(
            g_dict,
            set(l_inputs),
        )
        state_lookup_bs.append(state_lookup_b)
        missing_inputs_bs.append(missing_inputs_b)

    l_inputs = [n for n in l_inputs if n not in missing_inputs_a]
    for missing_inputs_b, r_inputs in zip(missing_inputs_bs, r_inputses):
        for n in missing_inputs_b:
            if n in r_inputs:
                r_inputs.remove(n)
    # change state
    state_lookup_b_final = {}
    r_inputs_final = []
    for idx, state_lookup_b in enumerate(state_lookup_bs):
        r_inputs = r_inputses[idx]
        for i in r_inputs:
            if i not in state_lookup_b:
                continue
            value = state_lookup_b.pop(i)
            state_lookup_b_final[f"{i}_{idx}"] = value
            r_inputs_final.append(f"{i}_{idx}")
    # we can directly get possible relations since all graphs have the same inputs
    possible_relations = []
    for input in l_inputs:
        left = [input]
        right = [f"{input}_{idx}" for idx in range(len(r_inputses))]
        right = [i for i in right if i in r_inputs_final]
        relation = PossibleRelation(left, right)
        possible_relations.append(relation)
    relations += infer_relations(
        possible_relations,
        l_inputs,
        r_inputs_final,
        state_lookup_a,
        state_lookup_b_final,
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
    removed_names = []
    for na in list(nodes_a):
        for nb in list(nodes_b):
            if "input_ids" in na and "input_ids" in nb:
                relations.append(
                    InputRelation(
                        kind=[Flatten(), Cast(dtype_name="int32")],
                        left=[na],
                        right=[nb],
                    )
                )
                removed_names.append((na, nb))
                break
            if "position" in na and "position" in nb:
                relations.append(
                    InputRelation(
                        kind=[Flatten()],
                        left=[na],
                        right=[nb],
                    )
                )
                removed_names.append((na, nb))
                break
            if "inputs_embeds_" in na and "inputs_embeds_" in nb:
                relations.append(InputRelation(kind=(), left=[na], right=[nb]))
                removed_names.append((na, nb))
                break
    for na, nb in removed_names:
        if na in nodes_a:
            nodes_a.remove(na)
        if nb in nodes_b:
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
    def _infer_single_relation(
        left_name: str,
        right_name: str,
    ) -> Optional[InputRelation]:
        left_tensor = dict_a[left_name]
        right_tensor = dict_b[right_name]
        relation_kinds = relate(
            left_tensor,
            right_tensor,
            atol=1e-5,
            rtol=1e-5,
            is_input=True,
            max_depth=3,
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
        if isinstance(relation_kinds, UnRelated):
            return None
        return InputRelation(
            kind=relation_kinds,
            left=[left_name],
            right=[right_name],
            reverse=reverse,
        )

    relations = []
    for prelation in possible_relations:
        if len(prelation.left) == 1 and len(prelation.right) == 1:
            left_name = prelation.left[0]
            right_name = prelation.right[0]
            relation = _infer_single_relation(left_name, right_name)
            if relation is not None:
                relations.append(relation)
                l_inputs.remove(left_name)
                r_inputs.remove(right_name)
        elif len(prelation.left) == 1:
            left_name = prelation.left[0]
            right_names = prelation.right
            left_tensor = dict_a[left_name]
            right_tensors = [dict_b[rn] for rn in right_names]
            # atol/rtol is more strict here since we are comparing actual tensors
            relation_kinds = relates(
                left_tensor,
                right_tensors,
                atol=1e-5,
                rtol=1e-5,
                max_depth=3,
            )
            if not isinstance(relation_kinds, UnRelated):
                relations.append(
                    InputRelation(
                        kind=relation_kinds,
                        left=[left_name],
                        right=right_names,
                        # we assume concat is always right
                        reverse=True,
                    )
                )
                l_inputs.remove(left_name)
                for right_name in right_names:
                    r_inputs.remove(right_name)
            else:
                matched_rights = []
                for right_name in right_names:
                    relation = _infer_single_relation(left_name, right_name)
                    if relation is not None:
                        relations.append(relation)
                        matched_rights.append(right_name)
                if matched_rights:
                    l_inputs.remove(left_name)
                    for right_name in matched_rights:
                        r_inputs.remove(right_name)
                else:
                    raise NotImplementedError(
                        f"Failed to relate {left_name} to {right_names}"
                    )
        elif len(prelation.right) == 1:
            left_names = prelation.left
            right_name = prelation.right[0]
            right_tensor = dict_b[right_name]
            matched_left_names = None
            relation_kinds = UnRelated()
            for candidate_left_names in permutations(left_names):
                left_tensors = [dict_a[ln] for ln in candidate_left_names]
                relation_kinds = relates(
                    right_tensor,
                    left_tensors,
                    atol=1e-5,
                    rtol=1e-5,
                    max_depth=3,
                )
                if not isinstance(relation_kinds, UnRelated):
                    matched_left_names = list(candidate_left_names)
                    break
            if matched_left_names is not None:
                relations.append(
                    InputRelation(
                        kind=relation_kinds,
                        left=matched_left_names,
                        right=[right_name],
                    )
                )
                for left_name in matched_left_names:
                    l_inputs.remove(left_name)
                r_inputs.remove(right_name)
            else:
                raise NotImplementedError(
                    f"Failed to relate {left_names} to {right_name}"
                )
        else:
            raise NotImplementedError(
                f"Unsupported many-to-many relation: {prelation.left} vs {prelation.right}"
            )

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
    filtered_state_keys = [
        key
        for key in state_dict.keys()
        if not (
            key.endswith(".qweight_type")
            and not any("qweight_type" in input_name for input_name in inputs)
        )
    ]
    service = llm_service or build_default_llm_service()
    resolver = LLMRelationResolver(service)
    name_pairs = resolver.resolve(filtered_state_keys, sorted(unmatched_inputs))

    for state_keys, input_names in name_pairs:
        if not state_keys or not input_names:
            continue
        if not (len(state_keys) == len(input_names) == 1):
            logger.warning(
                "Skipping relation with mismatched lengths: %s vs %s",
                state_keys,
                input_names,
            )
            continue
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
    parser.add_argument(
        "--f_path", help="Path to the first traced model graph", required=True
    )
    parser.add_argument(
        "--g_path",
        nargs="+",
        help="Path(s) to the second traced model graph(s)",
        required=True,
    )
    parser.add_argument(
        "--f_state",
        help="Path to the first traced model graph state dict",
        required=True,
    )
    parser.add_argument(
        "--g_state",
        nargs="+",
        help="Path(s) to the second traced model graph state dict(s)",
        required=True,
    )
    parser.add_argument(
        "--output",
        help="Destination JSON file (single) or output directory/prefix (multi)",
        required=True,
    )
    args = parser.parse_args()

    setup_logging()
    assert len(args.g_path) == len(
        args.g_state
    ), "Number of g_path and g_state must match"
    if len(args.g_path) == 1:
        infer_and_dump_relations(
            args.f_path,
            args.g_path[0],
            args.f_state,
            args.g_state[0],
            args.output,
        )
    else:
        infer_and_dump_relations_parallel(
            args.f_path,
            args.g_path,
            args.f_state,
            args.g_state,
            args.output,
        )
