from src.pipeline.compt import F


def add_k[k: Int](x: Int) -> Int:
    return x + k


def mul_k[k: Int](x: Int) -> Int:
    return x * k


def sum_four(v: Tuple[Int, Int, Int, Int]) -> Int:
    return v[0] + v[1] + v[2] + v[3]


def main():
    comptime par_of_par = (F[add_k[1]] & F[mul_k[2]]) & (
        F[add_k[3]] & F[mul_k[4]]
    )
    comptime reduced = par_of_par | F[sum_four]
    comptime par = F[mul_k[2]] & F[mul_k[3]]
    comptime ct_pair = par.comptime_run[4]
    _ = reduced(5)
    _ = ct_pair[0]
