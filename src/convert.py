import ast
import torch
from dtype import resolve_type
from graph import Graph, Node
from config import DEVICE, SHAPE_DIV


EXEC_GLOBALS = {
    "torch": torch,
    "device": torch.device,
}


class Converter(ast.NodeVisitor):
    def __init__(self, path: str, suffix: str):
        self.graph = Graph(path, suffix=suffix)
        self.functions = {}
        self.stacks = [{}]
        self.imports = {}
        self.envs = {}

    @staticmethod
    def convert(path: str, suffix: str="") -> Graph:
        converter = Converter(path, suffix)
        with open(path, "r") as f:
            source_code = f.read()
        # eliminate device index
        for i in range(2):
            src = f"device(type='cuda', index={i})"
            dst = f"device(type='cuda')"
            source_code = source_code.replace(src, dst)
        source_code = source_code.replace("cpu", "cuda")
        source_code = source_code.replace("cuda", DEVICE.type)
        tree = ast.parse(source_code)
        tree = inplace_rewrite(tree)
        if SHAPE_DIV > 1:
            tree = ScaleConstTransformer(SHAPE_DIV).visit(tree)
            ast.fix_missing_locations(tree)
        converter.visit(tree)
        return converter.graph

    def visit_ClassDef(self, node: ast.ClassDef):
        assert node.name == "GraphModule"
        for class_def in node.body[1:]:
            assert len(class_def.body) == 1
            assert isinstance(class_def.body[0], ast.FunctionDef)
            self.functions[f"self.{class_def.name}"] = class_def.body[0]
        main = node.body[0]
        assert isinstance(main, ast.FunctionDef)
        args = main.args.args[1:]  # skip self
        for arg in args:
            name = arg.arg
            node = Node(
                name=name, op="input", args=[], kwargs={}, is_method=False, src=name
            )
            node.type = resolve_type(arg.annotation.value, self.envs)
            self.graph.add_node(node)
            self.stacks[-1][name] = node
        results = self.visit_FunctionDef(main)
        if isinstance(results, Node):
            results = [results]
        for node in results:
            assert isinstance(node, Node)
        self.graph.outputs = results
        self.stacks.pop()
        assert len(self.stacks) == 0

    def visit_FunctionDef(self, node: ast.FunctionDef):
        for stmt in node.body:
            value = self.visit(stmt)
            if isinstance(stmt, ast.Return):
                assert value is not None
                return value
        raise ValueError("No return statement found in function")

    def visit_Tuple(self, node: ast.Tuple):
        elements = [self.visit(elt) for elt in node.elts]
        return elements

    def visit_List(self, node):
        elements = [self.visit(elt) for elt in node.elts]
        return elements

    def visit_Return(self, node):
        return self.visit(node.value)

    def visit_Assign(self, node: ast.Assign):
        # print(ast.unparse(node))
        value = self.visit(node.value)
        if value is None:  # clean the corresponding name
            # print(ast.dump(node.value))
            assert isinstance(node.value, ast.Constant)
            for target in node.targets:
                assert isinstance(target, ast.Name)
                # inplace_rewrite may cause this
                if target.id in self.stacks[-1]:
                    self.stacks[-1].pop(target.id)
        else:
            assert isinstance(value, Node) or isinstance(value, list)
            for target in node.targets:
                assert isinstance(target, ast.Name)
                self.stacks[-1][target.id] = value
                if isinstance(value, Node):
                    value.name = target.id  # give the node a name
                    if "submod_" not in ast.unparse(node.value):
                        value.src = ast.unparse(
                            node.value
                        )  # give the node a source code

    def visit_AugAssign(self, node: ast.AugAssign):
        assert isinstance(
            node.target, ast.Name
        ), f"Unsupported AugAssign target: {ast.dump(node.target)}"
        left = self.visit(node.target)
        right = self.visit(node.value)
        op = type(node.op).__name__
        value = Node(name=node.target.id, op=op, args=[left, right], kwargs={}, is_method=False)
        value.src = ast.unparse(node)
        self.graph.add_node(value)
        self.stacks[-1][node.target.id] = value
        return value

    # assign with annotation
    def visit_AnnAssign(self, node: ast.AnnAssign):
        value = self.visit(node.value)
        assert isinstance(value, Node)
        assert isinstance(node.target, ast.Name)
        value.name = node.target.id  # give the node a name
        self.stacks[-1][node.target.id] = value
        assert isinstance(node.annotation.value, str)
        # give the node a type
        value.type = resolve_type(node.annotation.value, self.envs)
        # give the node a source code
        value.src = ast.unparse(node.value)

    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        op = type(node.op).__name__
        node = Node(name=None, op=op, args=[left, right], kwargs={}, is_method=False)
        self.graph.add_node(node)
        return node

    def visit_Compare(self, node: ast.Compare):
        assert len(node.ops) == 1
        assert len(node.comparators) == 1
        left = self.visit(node.left)
        right = self.visit(node.comparators[0])
        op = type(node.ops[0]).__name__
        node = Node(name=None, op=op, args=[left, right], kwargs={}, is_method=False)
        self.graph.add_node(node)
        return node

    def visit_Name(self, node: ast.Name):
        if node.id == "Ellipsis":
            return ...
        return self.stacks[-1][node.id]

    def visit_Attribute(self, node):
        return eval(ast.unparse(node), EXEC_GLOBALS)

    def visit_Call(self, node: ast.Call):
        func_str = ast.unparse(node.func)
        # print(func_str)
        if func_str in self.functions:
            # setup new stack
            new_stack = {}
            args = [self.visit(arg) for arg in node.args]
            for param, arg in zip(self.functions[func_str].args.args[1:], args):
                new_stack[param.arg] = arg
            self.stacks.append(new_stack)
            result = self.visit_FunctionDef(self.functions[func_str])
            self.stacks.pop()
            return result
        else:
            args = [self.visit(arg) for arg in node.args]
            kwargs = {}
            for arg in node.keywords:
                if isinstance(arg.value, ast.Name) and arg.value.id in self.stacks[-1]:
                    kwargs[arg.arg] = self.stacks[-1][arg.value.id]
                else:
                    kwargs[arg.arg] = eval(ast.unparse(arg.value), EXEC_GLOBALS)
            if isinstance(
                node.func, ast.Name
            ):  # position_embeds.to(device(type='cpu'))
                if func_str == "einops_einops_rearrange":
                    node = Node(
                        name=None,
                        op=func_str,
                        args=args,
                        kwargs=kwargs,
                        is_method=False,
                    )
                    self.graph.add_node(node)
                    return node
                # donot use graph node for now
                return eval(func_str, EXEC_GLOBALS)(*args, **kwargs)
            else:
                assert isinstance(node.func, ast.Attribute)
                first = node.func.value
                if (
                    isinstance(first, ast.Name) and first.id in self.stacks[-1]
                ):  # call on variable
                    func = node.func.attr  # attr is the actual function name
                    obj_node = self.stacks[-1][first.id]
                    node = Node(
                        name=None,
                        op=func,
                        args=[obj_node] + args,
                        kwargs=kwargs,
                        is_method=True,
                    )
                    self.graph.add_node(node)
                    return node
                else:
                    node = Node(
                        name=None,
                        op=func_str,
                        args=args,
                        kwargs=kwargs,
                        is_method=False,
                    )
                    self.graph.add_node(node)
                    return node

    def visit_Subscript(self, node: ast.Subscript):
        value = self.visit(node.value)
        if isinstance(value, Node):
            index = self.visit(node.slice)
            index = self.visit(node.slice)
            node = Node(
                name=None,
                op="__getitem__",
                args=[value, index],
                kwargs={},
                is_method=True,
            )
            self.graph.add_node(node)
            return node
        else:
            assert isinstance(value, list)
            index = self.visit(node.slice)
            return value[index]

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            if isinstance(value, int):
                return -value
            else:
                node = Node(
                    name=None,
                    op="Neg",
                    args=[value],
                    kwargs={},
                    is_method=False,
                )
                self.graph.add_node(node)
                return node
        elif isinstance(node.op, ast.Invert):
            node = Node(
                name=None,
                op="Invert",
                args=[value],
                kwargs={},
                is_method=False,
            )
            self.graph.add_node(node)
            return node
        else:
            raise NotImplementedError(f"Unary op {type(node.op)} not implemented")

    def visit_Constant(self, node):
        return node.value


class EffectfulSubmodCollector(ast.NodeVisitor):
    def __init__(self):
        self.effectful = set()

    def visit_ClassDef(self, node: ast.ClassDef):
        is_module = any(
            isinstance(b, ast.Attribute)
            and b.attr == "Module"
            or isinstance(b, ast.Name)
            and b.id == "Module"
            for b in node.bases
        )
        if not is_module:
            return

        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "forward":
                if self._is_effectful_forward(stmt):
                    self.effectful.add(node.name)

        # 继续找 nested class
        self.generic_visit(node)

    def _is_effectful_forward(self, fn: ast.FunctionDef):
        saw_kernel = False
        for stmt in fn.body:
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Call)
                and self._is_unified_attention(stmt.value)
            ):
                saw_kernel = True

            if isinstance(stmt, ast.Return):
                if isinstance(stmt.value, ast.Name):
                    return saw_kernel
                if isinstance(stmt.value, ast.Tuple) and len(stmt.value.elts) == 0:
                    return saw_kernel
        return False

    def _is_unified_attention(self, call: ast.Call):
        f = call.func
        return (
            isinstance(f, ast.Attribute)
            and f.attr == "unified_attention_with_output"
            and isinstance(f.value, ast.Attribute)
            and f.value.attr == "vllm"
            and isinstance(f.value.value, ast.Attribute)
            and f.value.value.attr == "ops"
            and isinstance(f.value.value.value, ast.Name)
            and f.value.value.value.id == "torch"
        )


class EffectfulRewriter(ast.NodeTransformer):
    def __init__(self, effectful_submods: set[str]):
        self.effectful = effectful_submods

    # ---------- rewrite submod forward ----------

    def visit_ClassDef(self, node: ast.ClassDef):
        if node.name in self.effectful:
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "forward":
                    self._rewrite_forward(stmt)
        self.generic_visit(node)
        return node

    def _rewrite_forward(self, fn: ast.FunctionDef):
        ret_var = None
        new_body = []

        for stmt in fn.body:
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Call)
                and self._is_unified_attention(stmt.value)
            ):
                ret_var = stmt.targets[0].id
                stmt.value.args.pop(-2)  # remove output buffer argument
                new_body.append(stmt)
                continue

            if isinstance(stmt, ast.Assign):
                # remove ret_var from cleanup
                stmt.targets = [
                    t
                    for t in stmt.targets
                    if not (isinstance(t, ast.Name) and t.id == ret_var)
                ]
                if stmt.targets:
                    new_body.append(stmt)
                continue

            if isinstance(stmt, ast.Return):
                stmt.value = ast.Name(id=ret_var, ctx=ast.Load())
                new_body.append(stmt)
                continue

            new_body.append(stmt)

        fn.body = new_body

    # ---------- rewrite call site ----------

    def visit_Assign(self, node: ast.Assign):
        self.generic_visit(node)

        if not isinstance(node.value, ast.Call):
            return node

        call = node.value
        if not (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.attr in self.effectful
        ):
            return node

        # last argument is output buffer
        out = call.args[-1]
        if isinstance(out, ast.Name):
            node.targets = [ast.Name(id=out.id, ctx=ast.Store())]

        return node

    def _is_unified_attention(self, call: ast.Call):
        f = call.func
        return (
            isinstance(f, ast.Attribute)
            and f.attr == "unified_attention_with_output"
            and isinstance(f.value, ast.Attribute)
            and f.value.attr == "vllm"
            and isinstance(f.value.value, ast.Attribute)
            and f.value.value.attr == "ops"
            and isinstance(f.value.value.value, ast.Name)
            and f.value.value.value.id == "torch"
        )


class InplaceMethodResultRewriter(ast.NodeTransformer):
    def _inplace_base_name(self, value: ast.AST) -> str | None:
        if not isinstance(value, ast.Call):
            return None
        if not isinstance(value.func, ast.Attribute):
            return None
        method_name = value.func.attr
        if not method_name.endswith("_"):
            return None
        if method_name.startswith("__"):
            return None
        base = value.func.value
        if isinstance(base, ast.Name):
            return base.id
        return None

    def visit_Assign(self, node: ast.Assign):
        self.generic_visit(node)
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return node
        base_name = self._inplace_base_name(node.value)
        if base_name is None or node.targets[0].id == base_name:
            return node
        node.targets = [ast.Name(id=base_name, ctx=ast.Store())]
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self.generic_visit(node)
        if not isinstance(node.target, ast.Name):
            return node
        base_name = self._inplace_base_name(node.value)
        if base_name is None or node.target.id == base_name:
            return node
        node.target = ast.Name(id=base_name, ctx=ast.Store())
        return node


def inplace_rewrite(tree: ast.AST) -> ast.AST:
    collector = EffectfulSubmodCollector()
    collector.visit(tree)
    rewriter = EffectfulRewriter(collector.effectful)
    tree = rewriter.visit(tree)
    tree = InplaceMethodResultRewriter().visit(tree)
    ast.fix_missing_locations(tree)
    return tree


class ScaleConstTransformer(ast.NodeTransformer):
    def __init__(self, scale: int):
        self.scale = scale

    def visit_Constant(self, node: ast.Constant):
        value = node.value
        if isinstance(value, int):
            if value != 0 and value % self.scale == 0:
                new_value = value // self.scale
                return ast.copy_location(ast.Constant(value=new_value), node)
        return node


if __name__ == "__main__":
    # example usage
    source = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.submod_1 = submod_1()

    def forward(self, getitem, s72, getitem_1, getitem_2, getitem_3):
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3)
        return getitem_3

    class submod_1(torch.nn.Module):
        def forward(self, query, s72, key, value, output_1):
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query, key, value, output_1, "transformer.h.0.attn.attn"
                )
            )
            query = key = value = output_1 = unified_attention_with_output = None
            return ()
"""

    tree = ast.parse(source)

    tree = inplace_rewrite(tree)
    print(ast.unparse(tree))
