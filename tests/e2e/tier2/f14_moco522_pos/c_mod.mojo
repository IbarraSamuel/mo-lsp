from s_mod import S


__extension S:
    def extra(self) -> Int:
        return self.x + 2
