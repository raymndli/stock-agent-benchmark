"""Bounded Decimal arithmetic for verifying research report calculations."""

import ast
import json
import operator
import re
from decimal import Context, Decimal, DecimalException, ROUND_HALF_UP, localcontext

from .loader import Record

_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_FUNCTION_ARITY = {"abs": (1,), "round": (1, 2), "yoy_pct": (2,), "ratio": (2,), "margin_pct": (2,), "diff_pp": (2,)}
_CONTEXT = Context(prec=50, rounding=ROUND_HALF_UP, Emin=-100, Emax=100)


def _bounded(number: Decimal) -> Decimal:
    if abs(number.adjusted()) > 100 or not number.is_finite():
        raise ValueError("数字超出计算范围。")
    return number


def _calculate(node: ast.AST, expression: str) -> Decimal:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        token = ast.get_source_segment(expression, node)
        if not token or not _NUMBER.fullmatch(token):
            raise ValueError("仅支持十进制数字。")
        number = Decimal(token)
        if abs(number.as_tuple().exponent) > 150:
            raise ValueError("数字指数超出计算范围。")
        return _bounded(number)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        value = _calculate(node.operand, expression)
        return value if isinstance(node.op, ast.UAdd) else value.copy_negate()
    if isinstance(node, ast.BinOp) and (operation := _OPERATORS.get(type(node.op))) is not None:
        return _bounded(operation(_calculate(node.left, expression), _calculate(node.right, expression)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if len(node.args) not in _FUNCTION_ARITY.get(name, ()):
            raise ValueError("函数名称或参数个数无效。")
        inputs = [_calculate(arg, expression) for arg in node.args]
        if name == "abs":
            return inputs[0].copy_abs()
        if name == "round":
            places = inputs[1] if len(inputs) == 2 else Decimal(0)
            if places != places.to_integral_value() or not -20 <= places <= 20:
                raise ValueError("舍入位数须为 -20 到 20 之间的整数。")
            return _bounded(inputs[0].quantize(Decimal(1).scaleb(-int(places))))
        left, right = inputs
        if name == "yoy_pct":
            return _bounded((left - right) / abs(right) * 100)
        if name == "margin_pct":
            return _bounded(left / right * 100)
        if name == "diff_pp":
            return _bounded(left - right)
        return _bounded(left / right)
    raise ValueError("表达式含有不支持的语法。")


def safe_calculate(expression: str) -> Record:
    """Return a decimal string on success or a Chinese error message on failure.

    margin_pct takes numerator and denominator. diff_pp takes two percentage
    values, and yoy_pct uses the absolute value of the prior period as divisor.
    """
    if not isinstance(expression, str) or len(expression) > 512 or not expression.strip():
        return {"ok": False, "error": "请输入不超过 512 个字符的算式。"}
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 128:
            raise ValueError("算式超出复杂度上限。")
        with localcontext(_CONTEXT):
            return {"ok": True, "value": format(_calculate(tree.body, expression), "f")}
    except ValueError as error:
        return {"ok": False, "error": str(error) if not isinstance(error, UnicodeError) else "算式字符无效。"}
    except (SyntaxError, RecursionError):
        return {"ok": False, "error": "算式语法无效。"}
    except DecimalException:
        return {"ok": False, "error": "算式无法在允许的数值范围内计算，请检查除数及数值大小。"}


def inspect_calculator_tool():
    """Return the calculator as an Inspect tool with a JSON text result."""
    from inspect_ai.tool import tool

    @tool
    def calculator():
        async def execute(expression: str) -> str:
            """Verify arithmetic using decimal values and half-up rounding.

            Args:
                expression: Arithmetic using +, -, *, /, abs, round, yoy_pct,
                    ratio, margin_pct, or diff_pp and decimal numeric literals.
            """
            return json.dumps(safe_calculate(expression), ensure_ascii=False)

        return execute

    return calculator()
