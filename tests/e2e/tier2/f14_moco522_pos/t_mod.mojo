from s_mod import S


trait MyTrait:
    def m(self) -> Int:
        ...


__extension S(MyTrait):
    def m(self) -> Int:
        return self.x + 1
