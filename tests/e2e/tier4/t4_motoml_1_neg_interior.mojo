from src.types.one_of import OneOf


def main():
    var o = OneOf[Int, String](42)
    ref r = o[Int]
    o = OneOf[Int, String]("new")
    _ = r
