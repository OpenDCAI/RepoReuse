"""Name-based reuse heuristic, excluding imports alone and obvious local bindings."""
from __future__ import annotations

import ast


def module_name(path: str, source_root: str = "") -> str:
    name = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    return name.removeprefix(source_root.replace("/", ".") + ".") if source_root else name


class _Bindings(ast.NodeVisitor):
    def __init__(self):
        self.names: dict[str, str | None] = {}
        self.outer = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names[node.id] = None

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name != "*":
                self.names[alias.asname or alias.name] = alias.name

    def visit_Import(self, node):
        for alias in node.names:
            self.names[alias.asname or alias.name.split(".")[0]] = None

    def visit_FunctionDef(self, node):
        self.names[node.name] = None

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node):
        pass

    visit_ListComp = visit_Lambda
    visit_SetComp = visit_Lambda
    visit_DictComp = visit_Lambda
    visit_GeneratorExp = visit_Lambda

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names[node.name] = None
        self.generic_visit(node)

    def visit_Global(self, node):
        self.outer.update(node.names)

    visit_Nonlocal = visit_Global


def _bindings(body, args=None):
    visitor = _Bindings()
    for node in body:
        visitor.visit(node)
    names = {k: v for k, v in visitor.names.items() if k not in visitor.outer}
    if args:
        parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        parameters += [p for p in (args.vararg, args.kwarg) if p]
        for parameter in parameters:
            names.setdefault(parameter.arg, None)
    return names


class _References(ast.NodeVisitor):
    def __init__(self):
        self.names = set()
        self.scopes = []

    def block(self, body, kind="function", args=None):
        self.scopes.append((kind, _bindings(body, args)))
        for node in body:
            self.visit(node)
        self.scopes.pop()

    def visit_Module(self, node):
        self.block(node.body, "module")

    def visit_Name(self, node):
        if not isinstance(node.ctx, ast.Load):
            return
        name = node.id
        for index in range(len(self.scopes) - 1, -1, -1):
            kind, bindings = self.scopes[index]
            if kind == "class" and index != len(self.scopes) - 1:
                continue
            if node.id in bindings:
                name = bindings[node.id]
                break
        if name is not None:
            self.names.add(name)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            self.names.add(node.attr)
        self.visit(node.value)

    def visit_Import(self, node):
        pass

    visit_ImportFrom = visit_Import

    def defaults(self, args):
        for value in [*args.defaults, *args.kw_defaults]:
            if value is not None:
                self.visit(value)

    def visit_FunctionDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.defaults(node.args)
        self.block(node.body, args=node.args)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self.defaults(node.args)
        self.block([node.body], args=node.args)

    def visit_ClassDef(self, node):
        for value in [*node.decorator_list, *node.bases, *(k.value for k in node.keywords)]:
            self.visit(value)
        self.block(node.body, "class")

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
        self.visit(node.target)

    def comprehension(self, node, values):
        self.visit(node.generators[0].iter)
        self.scopes.append(("function", {}))
        for index, generator in enumerate(node.generators):
            if index:
                self.visit(generator.iter)
            self.scopes[-1][1].update({n.id: None for n in ast.walk(generator.target)
                                      if isinstance(n, ast.Name)})
            for condition in generator.ifs:
                self.visit(condition)
        for value in values:
            self.visit(value)
        self.scopes.pop()

    def visit_ListComp(self, node):
        self.comprehension(node, [node.elt])

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node):
        self.comprehension(node, [node.key, node.value])


def resolve_uses(source: str, symbols) -> dict[str, bool | None]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return dict.fromkeys(symbols)
    visitor = _References()
    visitor.visit(tree)
    return {symbol: symbol.rsplit(".", 1)[-1] in visitor.names for symbol in symbols}
