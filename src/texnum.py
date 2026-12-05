import numpy as np


def num(x, nd=1):
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s
    return "$-$" + s if x < 0 else s


def macro(name, value):
    v = str(value).replace("$-$", "-")
    if v.startswith("-"):
        v = r"\ensuremath{-}" + v[1:]
    return "\\newcommand{\\" + name + "}{" + v + "}"
