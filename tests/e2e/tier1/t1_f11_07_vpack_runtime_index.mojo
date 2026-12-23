def f[*Ts: Copyable](*args: *Ts, idx: Int):
    _ = args[idx]


def main():
    f(1, "a", idx=0)
