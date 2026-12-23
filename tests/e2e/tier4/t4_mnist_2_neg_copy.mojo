from gpu_mem import DeviceMatrix


def take_copy[T: Copyable](x: T):
    pass


def bad_copy(d: DeviceMatrix[DType.float32, 2, 2]):
    take_copy(d)
