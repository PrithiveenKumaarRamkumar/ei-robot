"""Safe evaluator for the small `when:` expressions in rules.yaml.

Allowed: numbers, strings, True/False, variable names, `emotion.<name>`, comparisons
(< <= > >= == !=), `and`, `or`, `not`, unary minus, + - * /, parentheses. Nothing else —
no function calls, indexing or imports — so editing the rules file can't run code.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

_CMP = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class RuleError(ValueError):
    pass


class Expr:
    def __init__(self, src: str):
        self.src = src
        try:
            self.tree = ast.parse(src, mode="eval")
        except SyntaxError as e:
            raise RuleError(f"bad expression {src!r}: {e.msg}") from None
        self._check(self.tree.body)

    def _check(self, n: ast.AST) -> None:
        if isinstance(n, ast.BoolOp):
            for v in n.values:
                self._check(v)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.Not, ast.USub)):
            self._check(n.operand)
        elif isinstance(n, ast.Compare) and all(type(o) in _CMP for o in n.ops):
            self._check(n.left)
            for c in n.comparators:
                self._check(c)
        elif isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            self._check(n.left)
            self._check(n.right)
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            pass
        elif isinstance(n, (ast.Name, ast.Constant)):
            pass
        else:
            raise RuleError(f"not allowed in rules: {ast.dump(n)[:60]} (in {self.src!r})")

    def __call__(self, env: dict[str, Any]) -> Any:
        return self._eval(self.tree.body, env)

    def _eval(self, n: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in ("True", "False"):
                return n.id == "True"
            if n.id not in env:
                raise RuleError(f"unknown variable {n.id!r} in {self.src!r}")
            return env[n.id]
        if isinstance(n, ast.Attribute):
            ns = env.get(n.value.id)
            if not isinstance(ns, dict) or n.attr not in ns:
                raise RuleError(f"unknown variable {n.value.id}.{n.attr} in {self.src!r}")
            return ns[n.attr]
        if isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And):
                return all(self._eval(v, env) for v in n.values)
            return any(self._eval(v, env) for v in n.values)
        if isinstance(n, ast.UnaryOp):
            v = self._eval(n.operand, env)
            return (not v) if isinstance(n.op, ast.Not) else -v
        if isinstance(n, ast.BinOp):
            return _BIN[type(n.op)](self._eval(n.left, env), self._eval(n.right, env))
        if isinstance(n, ast.Compare):
            left = self._eval(n.left, env)
            for op, c in zip(n.ops, n.comparators):
                right = self._eval(c, env)
                if not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        raise RuleError(f"cannot evaluate {self.src!r}")
