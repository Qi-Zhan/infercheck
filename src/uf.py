class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.comp = [[i] for i in range(n)]  # root only

    def mkset(self):
        nid = len(self.parent)
        self.parent.append(nid)
        self.size.append(1)
        self.comp.append([nid])
        return nid

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return

        # union by size
        if self.size[rx] < self.size[ry]:
            rx, ry = ry, rx

        # attach ry to rx
        self.parent[ry] = rx
        self.size[rx] += self.size[ry]

        # merge list
        self.comp[rx].extend(self.comp[ry])
        self.comp[ry] = []

    def get_class_members(self, x):
        return self.comp[self.find(x)]
