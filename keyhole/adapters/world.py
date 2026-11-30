"""Evaluate the side-effect-free fragment of a deployment condition."""
import ast


def decide(test, flag_name, world, config):
    unknown = object()
    pins = {}

    def evaluate(expr, truth_only=False):
        if isinstance(expr, ast.Constant) and (type(expr.value) in (bool, str) or expr.value is None):
            return expr.value
        if isinstance(expr, (ast.Name, ast.Attribute)):
            name = flag_name(expr)
            if name is None:
                raise ValueError
            boolean = config.boolean(name)
            cls, _, field = name.rpartition(".")
            if not (boolean or name in config.module_flags
                    or config.purity._field_type(cls, field) == ("val", "str")):
                raise ValueError
            if name not in world:
                return unknown
            value = world[name]
            pins[name] = value
            if boolean:
                return {"true": True, "false": False}.get(value, unknown)
            return value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            value = evaluate(expr.operand, truth_only=True)
            return unknown if value is unknown else not value
        if isinstance(expr, ast.BoolOp):
            # Validate every operand before short-circuiting. Python returns the
            # operand itself, which also matters in a surrounding comparison.
            values = [evaluate(v, truth_only=truth_only) for v in expr.values]
            if isinstance(expr.op, ast.And):
                if all(v is not unknown for v in values):
                    return next((v for v in values if not v), values[-1])
                if truth_only and any(v is not unknown and not v for v in values):
                    return False
            elif all(v is not unknown for v in values):
                return next((v for v in values if v), values[-1])
            elif truth_only and any(v is not unknown and v for v in values):
                return True
            return unknown
        if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
            left, right = expr.left, expr.comparators[0]
            if not isinstance(left, ast.Constant) and not isinstance(right, ast.Constant):
                raise ValueError
            a, b = evaluate(left), evaluate(right)
            if a is unknown or b is unknown:
                return unknown
            op = expr.ops[0]
            if isinstance(op, (ast.Is, ast.IsNot)):
                if any(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in (left, right)):
                    raise ValueError
                return (a is b) != isinstance(op, ast.IsNot)
            if isinstance(op, (ast.Eq, ast.NotEq)):
                return (a == b) != isinstance(op, ast.NotEq)
        raise ValueError

    try:
        value = evaluate(test, truth_only=True)
    except ValueError:
        return None
    if value is unknown or not pins:
        return None
    return bool(value), tuple(pins.items())
