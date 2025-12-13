import ast
import torch
from dtype import resolve_type
from graph import Graph, Node

EXEC_GLOBALS = {"torch": torch, "device": torch.device}


class Converter(ast.NodeVisitor):
    def __init__(self, path: str):
        self.graph = Graph(path)
        self.functions = {}
        self.stacks = [{}]
        self.imports = {}
        self.envs = {}

    @staticmethod
    def convert(path: str) -> Graph:
        converter = Converter(path)
        with open(path, "r") as f:
            source_code = f.read()
        # we prefer cuda device for performance
        source_code = source_code.replace("cpu", "cuda")
        source_code = source_code.replace("cuda", "cpu")
        tree = ast.parse(source_code)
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
                self.stacks[-1].pop(target.id)
        else:
            assert isinstance(value, Node) or isinstance(value, list)
            for target in node.targets:
                assert isinstance(target, ast.Name)
                self.stacks[-1][target.id] = value
                if isinstance(value, Node):
                    value.name = target.id  # give the node a name
                    if "submod_" not in ast.unparse(node.value):
                        value.src = ast.unparse(node.value)  # give the node a source code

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
                return Node(
                    name=None,
                    op="Neg",
                    args=[value],
                    kwargs={},
                    is_method=False,
                )
        else:
            raise NotImplementedError(f"Unary op {type(node.op)} not implemented")

    def visit_Constant(self, node):
        return node.value
