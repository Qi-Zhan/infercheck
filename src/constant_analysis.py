from __future__ import annotations


from dtype import SymbolType
from graph import Node


class ConstantAnalyzer:
    def __init__(self):
        self.memo: dict[int, bool] = {}

    def _arg_is_constant(self, arg) -> bool:
        if isinstance(arg, Node):
            return self.is_constant(arg)
        if isinstance(arg, (list, tuple)):
            return all(self._arg_is_constant(item) for item in arg)
        if isinstance(arg, slice):
            return all(
                self._arg_is_constant(item)
                for item in (arg.start, arg.stop, arg.step)
                if item is not None
            )
        return True

    def set_constant(self, node: Node, is_const: bool):
        self.memo[node.id] = is_const

    def is_constant(self, node: Node) -> bool:
        nid = node.id
        if nid in self.memo:
            return self.memo[nid]

        node_name = node.name or ""

        # TODO: we consider nodes with SymbolType as constant
        if node.type is not None and isinstance(node.type, SymbolType):
            self.memo[nid] = True
            return True

        if (
            "rotary_emb_buffers_inv_freq_" in node_name
            or "rotary_emb_buffers_cos_sin_cache_" in node_name
            or "causal_mask" in node_name
            or "size" == node.op
        ):
            self.memo[nid] = True
            return True

        if node.op == "input":
            self.memo[nid] = False
            return False

        self.memo[nid] = False  # break potential cycles
        if all(self._arg_is_constant(arg) for arg in node.args) and all(
            self._arg_is_constant(val) for val in node.kwargs.values()
        ):
            self.memo[nid] = True

        return self.memo[nid]


ConstantAnalyzer = ConstantAnalyzer()
