from layout import row_major, stack_allocation


def main():
    var sa = stack_allocation[DType.float32, address_space=.BAD_SPACE](
        row_major[4, 4]()
    )
    _ = sa
