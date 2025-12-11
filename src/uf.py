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


# class UnionFind:
#     def __init__(self, size):
#         # initially each element is its own parent
#         self.parent: list[int] = list(range(size))
#         self.dirty: bool = False

#     def mkset(self) -> int:
#         nid = len(self.parent)
#         self.parent.append(nid)
#         return nid

#     def find(self, nid: int) -> int:
#         # leaders are the fixed points of the parent function
#         if self.parent[nid] == nid:
#             return nid

#         # for non-leaders, we conceptually just want to recurse on their parent
#         #   return self.find(self.parent[id])
#         # but we can do better by "path compression" to make future finds faster
#         leader = self.find(self.parent[nid])
#         self.parent[nid] = leader
#         return leader

#     def union(self, id1: int, id2: int) -> int:
#         l1 = self.find(id1)
#         l2 = self.find(id2)

#         # already in the same set
#         if l1 == l2:
#             return l1

#         # during rebuilding we will need to know if anything changed
#         self.dirty = True

#         # pick the lower id as "winner" -- not optimial, but simple
#         # could also use "union by rank" or "union by size"
#         if l1 <= l2:
#             self.parent[l2] = l1
#             return l1
#         else:
#             self.parent[l1] = l2
#             return l2
