enum Color:
    case red
    case blue


def pick_red() -> Color:
    return .red


def take_color(c: Color) -> Bool:
    return c != .blue


def check_param[c: Color = .red]() -> Bool:
    return c == .red


def main():
    var c: Color = .red
    _ = (
        take_color(c)
        and take_color(.blue)
        and (pick_red() == .red)
        and check_param[]()
    )
