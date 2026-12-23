from std.builtin.variadics import ParameterList
from std.collections import Array


def sum_pack[
    scale: Int, //, *vals: Int
](arr: Array[Int, scale]) -> Int where ParameterList[vals.values].length > 0:
    var total = len(arr)
    comptime PList = ParameterList[vals.values]()
    comptime for i in range(PList.length):
        total += PList[i] * scale
    return total


def main():
    var a: Array[Int, 2] = [1, 2]
    _ = sum_pack[3, 4, 5](a)
