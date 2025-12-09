# Union-Find (aka Disjoint Set)
# Copy from https://github.com/ztatlock/2024-marktoberdorf-egglog/blob/main/01-basics/uf.py and modified

from typing import Any


class UnionFind:
    def __init__(self, size):
        # initially each element is its own parent
        self.parent: list[int] = list(range(size))
        self.dirty: bool = False

    def mkset(self) -> int:
        nid = len(self.parent)
        self.parent.append(nid)
        return nid

    def find(self, nid: int) -> int:
        # leaders are the fixed points of the parent function
        if self.parent[nid] == nid:
            return nid

        # for non-leaders, we conceptually just want to recurse on their parent
        #   return self.find(self.parent[id])
        # but we can do better by "path compression" to make future finds faster
        leader = self.find(self.parent[nid])
        self.parent[nid] = leader
        return leader

    def union(self, id1: int, id2: int) -> int:
        l1 = self.find(id1)
        l2 = self.find(id2)

        # already in the same set
        if l1 == l2:
            return l1

        # during rebuilding we will need to know if anything changed
        self.dirty = True

        # pick the lower id as "winner" -- not optimial, but simple
        # could also use "union by rank" or "union by size"
        if l1 <= l2:
            self.parent[l2] = l1
            return l1
        else:
            self.parent[l1] = l2
            return l2


import unittest


class TestUF(unittest.TestCase):
    def test_mkset(self):
        uf = UnionFind()
        id0 = uf.mkset()
        id1 = uf.mkset()
        self.assertEqual(id0, 0)
        self.assertEqual(id1, 1)
        self.assertEqual(uf.parent, [0, 1])

    def test_find(self):
        uf = UnionFind()
        id0 = uf.mkset()
        id1 = uf.mkset()
        self.assertEqual(uf.find(id0), id0)
        self.assertEqual(uf.find(id1), id1)

    def test_union(self):
        uf = UnionFind()
        id0 = uf.mkset()
        id1 = uf.mkset()
        uf.union(id0, id1)
        self.assertEqual(uf.find(id0), uf.find(id1))
        self.assertTrue(uf.dirty)

    def test_union_and_find_with_path_compression(self):
        uf = UnionFind()
        id0 = uf.mkset()
        id1 = uf.mkset()
        id2 = uf.mkset()
        uf.union(id0, id1)
        uf.union(id1, id2)
        leader = uf.find(id2)
        # check path compression
        self.assertEqual(uf.parent[id2], leader)
        self.assertEqual(leader, uf.find(id0))
        self.assertEqual(leader, uf.find(id1))
        self.assertEqual(leader, uf.find(id2))


if __name__ == "__main__":

    print("\n# SAMPLE USAGE")

    uf = UnionFind()
    id0 = uf.mkset()
    id1 = uf.mkset()
    id2 = uf.mkset()
    id3 = uf.mkset()

    print(f"\nInitial sets:")
    print(f"  {uf.parent}")

    uf.union(id0, id1)
    print(f"\nAfter union(id0, id1):")
    print(f"  {uf.parent}")

    uf.union(id2, id3)
    print(f"\nAfter union(id2, id3):")
    print(f"  {uf.parent}")

    uf.union(id0, id2)
    print(f"\nAfter union(id0, id2):")
    print(f"  {uf.parent}")

    leader = uf.find(id3)
    print(f"\nLeader of id2: {leader}")

    print(f"\nSets after path compression (side effect of find on id2):")
    print(f"  {uf.parent}")

    print("\n\n# UNIT TESTS")
    unittest.main()
