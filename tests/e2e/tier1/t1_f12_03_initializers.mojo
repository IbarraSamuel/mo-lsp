from std.collections import Dict, List, Set


def main():
    var xs: List[Int] = [1, 2, 3]
    var empty: List[Int] = []
    var d: Dict[String, Int] = {}
    var s: Set[Int] = {1, 2}
    var arr = [1, 2]
    _ = len(xs) + len(empty) + len(d) + len(s) + len(arr)
