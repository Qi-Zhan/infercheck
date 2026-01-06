from convert import Converter
from config import setup_logging
from llm import LLMService, build_default_llm_service, LLMRelationResolver
from relation import (
    try_relate,
    Relation,
    relation_from_value,
    relation_to_string,
    is_hf2vllm,
    is_vllm2hf,
)

import json
import logging
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class InputRelation:
    kind: Relation
    left: list[str]
    right: list[str]
    info: Dict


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
        left_source=f_path,
        right_source=g_path,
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
                        relations.append(
                            InputRelation(
                                kind=Relation.Equal,
                                left=[na],
                                right=[nb],
                                info={},
                            )
                        )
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
        relation_kind = try_relate(
            left_tensor, right_tensor, atol=1e-5, rtol=1e-5, is_input=True
        )
        if relation_kind != Relation.UnRelated:
            relation_info: Dict[str, Any] = {}
            if relation_kind == Relation.HF2VLLM:
                num_heads = is_hf2vllm(left_tensor, right_tensor)
                if num_heads is None:
                    logger.warning(
                        "Failed to recover num_heads for HF2VLLM relation %s -> %s",
                        left_name,
                        right_name,
                    )
                    continue
                relation_info["num_heads"] = num_heads
            elif relation_kind == Relation.VLLM2HF:
                num_heads = is_vllm2hf(left_tensor, right_tensor)
                if num_heads is None:
                    logger.warning(
                        "Failed to recover num_heads for VLLM2HF relation %s -> %s",
                        left_name,
                        right_name,
                    )
                    continue
                relation_info["num_heads"] = num_heads
            relations.append(
                InputRelation(
                    kind=relation_kind,
                    left=[left_name],
                    right=[right_name],
                    info=relation_info,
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


def relations_to_serializable(relations: List[InputRelation]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for relation in relations:
        result.append(
            {
                "kind": relation_to_string(relation.kind),
                "left": relation.left,
                "right": relation.right,
                "info": relation.info,
            }
        )
    return result


def relations_from_serializable(data: List[Dict[str, Any]]) -> List[InputRelation]:
    relations: List[InputRelation] = []
    for entry in data:
        kind = relation_from_value(entry["kind"])
        info = entry.get("info", {})

        def _normalize_names(raw: Any) -> List[str]:
            if isinstance(raw, str):
                return [raw]
            if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
                return raw
            if raw is None:
                return []
            raise ValueError(
                f"Expected list[str] or str for relation entry, got {type(raw)!r}"
            )

        left_names = _normalize_names(entry.get("left"))
        right_names = _normalize_names(entry.get("right"))
        relations.append(
            InputRelation(
                kind=kind,
                left=left_names,
                right=right_names,
                info=info,
            )
        )
    return relations


def load_relations_from_json(path: str | Path) -> List[InputRelation]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        records = payload.get("relations")
        if records is None:
            raise ValueError(f"Relations JSON at {path} missing 'relations' field")
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"Unsupported relations JSON structure in {path}")
    return relations_from_serializable(records)


def dump_relations_to_json(
    relations: List[InputRelation],
    path: str | Path,
    left_source: Optional[str] = None,
    right_source: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    path = Path(path)
    metadata: Dict[str, Any] = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if left_source:
        metadata["left_graph"] = left_source
    if right_source:
        metadata["right_graph"] = right_source
    if extra_metadata:
        metadata.update(extra_metadata)
    payload = {"metadata": metadata, "relations": relations_to_serializable(relations)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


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
