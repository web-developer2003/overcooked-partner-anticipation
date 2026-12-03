"""List every global (module.name) a pickle would import, WITHOUT unpickling it."""
import pickletools
import sys


def scan(path):
    found = set()
    strings = []  # recent string pushes for STACK_GLOBAL
    with open(path, "rb") as f:
        for op, arg, _pos in pickletools.genops(f):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                strings.append(arg)
                strings = strings[-2:]
            elif op.name == "GLOBAL":
                found.add(arg.replace(" ", "."))
            elif op.name == "STACK_GLOBAL":
                found.add(".".join(strings[-2:]))
            elif op.name in ("MEMOIZE", "BINGET", "LONG_BINGET", "GET", "BINPUT", "LONG_BINPUT", "PUT"):
                pass
    return found


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p)
        for g in sorted(scan(p)):
            print("   ", g)
