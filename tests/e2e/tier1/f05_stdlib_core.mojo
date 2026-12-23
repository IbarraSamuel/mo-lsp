from std.collections import Dict, List, Optional


def check_std() -> Int:
    var d = Dict[Float64, Int]()
    d[1.5] = 42
    var xs = List[Int]()
    xs.append(10)
    var opt = Optional[Int](7)
    var tup: Tuple[Int, String] = (1, "ok")
    if case .Some(v) = opt:
        return v + xs[0] + tup[0]
    return 0
