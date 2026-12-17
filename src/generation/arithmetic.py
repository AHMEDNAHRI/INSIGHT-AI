"""Closed arithmetic vocabulary. Inputs are parsed from evidence, never executed."""
from decimal import Decimal

UNITS = {
    "m": ("length", 1), "km": ("length", 1000), "cm": ("length", Decimal(".01")),
    "g": ("mass", 1), "kg": ("mass", 1000), "wh": ("energy", 1), "kwh": ("energy", 1000),
    "mwh": ("energy", 1000000), "w": ("power", 1), "kw": ("power", 1000),
    "seconds": ("time", 1), "minutes": ("time", 60), "hours": ("time", 3600),
}


def convert(value, source, target):
    if source.casefold() == target.casefold():
        return Decimal(value)
    a, b = UNITS.get(source.casefold()), UNITS.get(target.casefold())
    if not a or not b or a[0] != b[0]:
        raise ValueError("Incompatible units")
    return Decimal(value) * a[1] / b[1]


def calculate(op, left, right, unit="", other=""):
    a, b = Decimal(left), Decimal(right)
    if not a.is_finite() or not b.is_finite() or max(abs(a), abs(b)) > Decimal("1e24"):
        raise ValueError("Invalid operand")
    if op != "multiply" or other:
        b = convert(b, other, unit)
    if op in ("divide", "ratio", "share") and not b or op == "change" and not a:
        raise ValueError("Zero denominator")
    ops = {"add": lambda: a+b, "subtract": lambda: a-b, "multiply": lambda: a*b,
           "divide": lambda: a/b, "ratio": lambda: a/b, "share": lambda: a/b*100,
           "change": lambda: (b-a)/abs(a)*100, "compare": lambda: abs(a-b)}
    if op not in ops:
        raise ValueError("Unsupported operation")
    return ops[op]()


def fmt(value):
    return f"{Decimal(value):,.4f}".rstrip("0").rstrip(".")
