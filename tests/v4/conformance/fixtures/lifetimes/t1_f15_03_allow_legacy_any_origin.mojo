struct LegacyHolder(Copyable, Deinitable):
    @__allow_legacy_any_origin_fields
    var p: Pointer[Int, MutAnyOrigin]

    def __init__(out self, p: Pointer[Int, MutAnyOrigin]):
        self.p = p


def main():
    pass
