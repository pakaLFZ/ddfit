"""A restricted arithmetic expression evaluator for derived parameters.

Derived parameters such as ``mu_p = mu_n * mu_ratio`` need an expression in
the config without the config becoming executable code. This evaluator walks
the abstract syntax tree and permits only arithmetic over names and numeric
literals, so a study file cannot import, call or attribute-access anything.
"""

from __future__ import annotations

import ast
import math

_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}

_UNARY = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

_FUNCTIONS = {
    "abs": abs,
    "min": min,
    "max": max,
    "log10": math.log10,
    "log": math.log,
    "exp": math.exp,
    "sqrt": math.sqrt,
}


class ExpressionError(ValueError):
    """Raised when an expression is malformed or uses a forbidden construct."""


def evaluate(expression: str, names: dict[str, float]) -> float:
    """Evaluate an arithmetic expression over named values.

    Parameters
    ----------
    expression
        Arithmetic over parameter names, numeric literals and the whitelisted
        functions ``abs``, ``min``, ``max``, ``log10``, ``log``, ``exp`` and
        ``sqrt``.
    names
        Mapping from name to numeric value.

    Returns
    -------
    float
        The evaluated result.

    Raises
    ------
    ExpressionError
        If the expression cannot be parsed, uses an unsupported node type, or
        references a name that is not in ``names``.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"invalid expression {expression!r}: {exc}") from exc
    return float(_eval_node(tree.body, names, expression))


def _eval_node(node: ast.AST, names: dict[str, float], source: str) -> float:
    """Recursively evaluate one AST node against the name table."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ExpressionError(f"{source!r}: only numeric literals are allowed")

    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ExpressionError(f"{source!r}: unknown name {node.id!r}")
        return float(names[node.id])

    if isinstance(node, ast.BinOp):
        operator = _BINARY.get(type(node.op))
        if operator is None:
            raise ExpressionError(f"{source!r}: unsupported operator")
        left = _eval_node(node.left, names, source)
        right = _eval_node(node.right, names, source)
        return operator(left, right)

    if isinstance(node, ast.UnaryOp):
        operator = _UNARY.get(type(node.op))
        if operator is None:
            raise ExpressionError(f"{source!r}: unsupported unary operator")
        return operator(_eval_node(node.operand, names, source))

    if isinstance(node, ast.Call):
        return _eval_call(node, names, source)

    raise ExpressionError(f"{source!r}: unsupported syntax {type(node).__name__}")


def _eval_call(node: ast.Call, names: dict[str, float], source: str) -> float:
    """Evaluate a call to one of the whitelisted functions."""
    if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
        raise ExpressionError(f"{source!r}: only {sorted(_FUNCTIONS)} may be called")
    if node.keywords:
        raise ExpressionError(f"{source!r}: keyword arguments are not allowed")
    args = [_eval_node(arg, names, source) for arg in node.args]
    return _FUNCTIONS[node.func.id](*args)
