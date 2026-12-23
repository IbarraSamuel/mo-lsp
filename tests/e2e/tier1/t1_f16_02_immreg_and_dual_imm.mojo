from std.collections import List


def use_int_list(mut xs: List[Int], v: Int):
    xs.append(v)


def read_two_strs(a: String, b: String) -> Int:
    return a.byte_length() + b.byte_length()


def main():
    var nums: List[Int] = [1, 2]
    use_int_list(nums, nums[0])
    var strs: List[String] = ["a", "b"]
    _ = read_two_strs(strs[0], strs[0])
