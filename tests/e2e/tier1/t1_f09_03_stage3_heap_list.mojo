def sum_list(n: Int) -> Int:
    var xs = List[Int]()
    for i in range(n):
        xs.append(i)
    var acc = 0
    for i in range(len(xs)):
        acc += xs[i]
    return acc


comptime TOTAL = sum_list(5)


def main():
    comptime assert TOTAL == 10
    _ = TOTAL
