class UnionFind:
    """UnionFind"""

    def __init__(self, n):
        self.parent = list(range(n))
        self.comp = [[i] for i in range(n)]  # root only
        self.data = [None] * n

    def mkset(self):
        nid = len(self.parent)
        self.parent.append(nid)
        self.comp.append([nid])
        self.data.append(None)
        return nid

    def find(self, x: int):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int, parents: list[dict[int, int]]) -> int:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return rx

        # attach ry to rx
        self.parent[ry] = rx

        # merge list
        self.comp[rx].extend(self.comp[ry])
        self.comp[ry] = []

        # release old data
        self.data[rx] = join(self.data[rx], self.data[ry])
        self.data[ry] = None

        # update parents:
        parents[rx].update(parents[ry])
        parents[ry].clear()
        return rx

    def get_class_members(self, x: int):
        return self.comp[self.find(x)]


import torch


def join(rx, ry):
    if isinstance(rx, torch.Tensor) and isinstance(ry, torch.Tensor):
        if rx.dtype == ry.dtype:
            return rx
        if len(rx.shape) != len(ry.shape):
            # return the one with smaller ndim
            if len(rx.shape) < len(ry.shape):
                return rx
            else:
                return ry
        # Both floating point: use lower precision
        if torch.is_floating_point(rx) and torch.is_floating_point(ry):
            bits1 = torch.finfo(rx.dtype).bits
            bits2 = torch.finfo(ry.dtype).bits
            if bits1 < bits2:
                return rx
            else:
                return ry
        # One is floating point: use its dtype
        if torch.is_floating_point(rx):
            return ry
        if torch.is_floating_point(ry):
            return rx
        # Neither floating point: can't align
        return rx
    return rx
