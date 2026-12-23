from s_mod import S
from t_mod import MyTrait
from c_mod import S as SExt


def needs_trait[T: MyTrait](x: T) -> Int:
    return x.m()


def main():
    var s = S(41)
    _ = needs_trait(s)
    var s2 = SExt(40)
    _ = s2.extra()
