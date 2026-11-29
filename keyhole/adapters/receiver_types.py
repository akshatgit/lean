"""Receiver compatibility API and ownership checks for mutable builtin containers."""
import ast

PURE = {
    "dict": {"get", "keys", "items", "values", "copy"},
    "list": {"copy"}, "set": {"copy"}, "tuple": set(),
    "str": {"strip", "lower", "upper", "replace", "split", "startswith", "endswith", "encode"},
    "bytes": {"strip", "lower", "upper", "replace", "split", "startswith", "endswith", "decode"},
    "int": {"bit_length"}, "float": {"is_integer"},
}
MUTATORS = {"append", "extend", "pop", "setdefault", "update", "add", "discard", "clear", "remove", "insert"}
METHODS = set.union(*PURE.values()) | MUTATORS


def private_literal(ctx, expr, purity=None):
    """A fresh display with no intervening references that could publish it."""
    def fresh(node):
        if isinstance(node, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
            return True
        return (isinstance(node, ast.Call) and purity is not None
                and purity.identity(ctx, node.func) in {("builtin", n) for n in ("list", "dict", "set")})

    if fresh(expr):
        return True
    if not isinstance(expr, ast.Name) or ctx.fn is None:
        return False
    items = ctx.bindings.get(expr.id, ())
    if len(items) != 1 or items[0][0] != "assign":
        return False
    value = items[0][1][0]
    if not fresh(value) or (value.lineno, value.col_offset) >= (expr.lineno, expr.col_offset):
        return False
    nodes = list(ast.walk(ctx.fn))
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) and expr.id in n.names for n in nodes):
        return False
    # A chained assignment can publish the very same literal into a mapped field.
    private_store = any(isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is value
                        and ((isinstance(n, ast.Assign) and len(n.targets) == 1
                              and isinstance(n.targets[0], ast.Name) and n.targets[0].id == expr.id)
                             or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                                 and n.target.id == expr.id)) for n in nodes)
    if not private_store:
        return False
    # Calling another modeled builtin method on this same fresh object does not publish it.
    if isinstance(value, (ast.Dict, ast.DictComp)):
        container = dict
    elif isinstance(value, (ast.List, ast.ListComp)):
        container = list
    elif isinstance(value, ast.Call):
        container = {"dict": dict, "list": list, "set": set}[purity.identity(ctx, value.func)[1]]
    else:
        container = set
    uses = {id(n.func.value) for n in nodes if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and not n.func.attr.startswith("_")
            and hasattr(container, n.func.attr)}
    if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and n is not ctx.fn
           and any(isinstance(load, ast.Name) and load.id == expr.id for load in ast.walk(n))
           for n in nodes):
        return False
    for n in nodes:
        if isinstance(n, (ast.Return, ast.If, ast.While, ast.For, ast.Subscript, ast.comprehension)):
            read = (n.value if isinstance(n, (ast.Return, ast.Subscript)) else
                    n.test if isinstance(n, (ast.If, ast.While)) else n.iter)
            uses.add(id(read))
        elif isinstance(n, ast.Call) and purity and purity.identity(ctx, n.func) in {
                ("builtin", k) for k in ("len", "sorted", "bool")}:
            uses.update(map(id, n.args))
    return all(id(n) in uses for n in nodes if isinstance(n, ast.Name)
               and n.id == expr.id and isinstance(n.ctx, ast.Load))


def probe(index, endpoints, executable, python=None):
    from .typefacts import probe as infer
    return infer(index, endpoints, executable, python)
