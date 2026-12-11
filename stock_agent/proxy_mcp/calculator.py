"""Evaluate a bounded arithmetic expression using a private decimal context."""

import ast
import math
import operator
from decimal import (
    ROUND_HALF_EVEN, Context, Decimal, DecimalException, DivisionByZero, InvalidOperation, Overflow, localcontext,
)

from .schemas import Record

_BINARY_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONTEXT = Context(
    prec=512, Emin=-1024, Emax=1024, rounding=ROUND_HALF_EVEN,
    traps=[DivisionByZero, InvalidOperation, Overflow],
)


def calculate(expression: str, precision: int | None = 4) -> Record:
    """Return the decimal result and its numeric, half-even rounded representation."""
    if not isinstance(expression, str) or len(expression) > 500 or not expression.strip():
        raise ValueError("Expression must contain 1 to 500 characters.")
    precision = 4 if precision is None else precision
    if type(precision) is not int or not 0 <= precision <= 10:
        raise ValueError("Precision must be an integer from 0 to 10.")

    source = expression.strip()
    try:
        tree = ast.parse(source, mode="eval")
        with localcontext(_CONTEXT):
            exact = _evaluate(tree.body, source)
            rounded = float(round(exact, precision))
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Invalid arithmetic expression.") from error
    except DecimalException as error:
        raise ValueError("Arithmetic operation is undefined or outside the supported range.") from error
    if not math.isfinite(rounded):
        raise ValueError("Result is outside the finite numeric range.")
    return {"expression": expression, "exact": str(exact), "rounded": rounded, "precision": precision}


def _evaluate(node: ast.expr, source: str) -> Decimal:
    if isinstance(node, ast.Constant):
        if type(node.value) is int:
            return Decimal(node.value)
        if type(node.value) is float and math.isfinite(node.value):
            # Use the original decimal digits instead of the AST's binary float.
            return +Decimal(ast.get_source_segment(source, node).replace("_", ""))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, source))
    elif isinstance(node, ast.BinOp):
        return _binary(node, source)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        return _function(node, source)
    raise ValueError("Only numeric literals, arithmetic operators, and abs, round, min, or max are supported.")


def _binary(node: ast.BinOp, source: str) -> Decimal:
    left = _evaluate(node.left, source)
    right = _evaluate(node.right, source)
    operation = type(node.op)
    if operation is ast.Pow:
        if left.copy_abs() > Decimal("1e12") or right.copy_abs() > 20:
            raise ValueError("Power requires an absolute base of at most 1e12 and an absolute exponent of at most 20.")
        result = left ** right
        if not result.is_finite():
            raise ValueError("Power result must be finite.")
        return result
    if operation not in _BINARY_OPERATORS:
        raise ValueError("Unsupported arithmetic operator.")
    if operation is ast.Div and right.is_zero():
        raise ValueError("Division by zero.")
    return _BINARY_OPERATORS[operation](left, right)


def _function(node: ast.Call, source: str) -> Decimal:
    name = node.func.id
    args = [_evaluate(arg, source) for arg in node.args]
    if name == "abs" and len(args) == 1:
        return args[0].copy_abs()
    if name in ("min", "max") and args:
        return (min if name == "min" else max)(args)
    if name == "round" and 1 <= len(args) <= 2:
        digits = args[1] if len(args) == 2 else Decimal(0)
        if digits != digits.to_integral_value() or digits.copy_abs() > 500:
            raise ValueError("round() digits must be an integer from -500 to 500.")
        return round(args[0], int(digits))
    raise ValueError("Unsupported function or argument count.")
