from egraph import EGraph
from graph import Node


class ExtractedNode:
    def __init__(self, id, name, op, args, kwargs):
        self.id = id
        self.name = name
        self.op = op
        self.args = args
        self.kwargs = kwargs


def extract(
    node: Node, egraph: EGraph, depth: int = 0, max_depth: int = 5
) -> tuple[ExtractedNode, int, set[int]]:
    s = set()
    # all equivalent nodes
    comps = [egraph.G.id2node[nid] for nid in egraph.uf.comp[egraph.uf.find(node.id)]]
    best, best_cost = None, -1
    for n in comps:
        skip = False
        temp_s = set()
        arg = n.args
        kwargs = n.kwargs
        # extract args
        new_args = []
        cost = 1
        for a in arg:
            if isinstance(a, Node):
                if egraph.find(a.id) == egraph.find(n.id):
                    skip = True
                    break
                if depth >= max_depth:
                    new_a = ExtractedNode(
                        id=a.id,
                        name=a.name,
                        op=a.op,
                        args=[],
                        kwargs={},
                    )
                    new_a.type = a.type
                    cost += 1
                    temp_s.add(a.id)
                else:
                    new_a, cost_a, s_a = extract(a, egraph, depth + 1, max_depth)
                    cost += cost_a
                    temp_s.update(s_a)
                new_args.append(new_a)
            elif isinstance(a, (list, tuple)):
                new_list = []
                for item in a:
                    if isinstance(item, Node):
                        if depth >= max_depth:
                            new_item = ExtractedNode(
                                id=item.id,
                                name=item.name,
                                op=item.op,
                                args=[],
                                kwargs={},
                            )
                            new_item.type = item.type
                            cost += 1
                            temp_s.add(item.id)
                        else:
                            new_item, cost_item, s_item = extract(
                                item, egraph, depth + 1, max_depth
                            )
                            cost += cost_item
                            temp_s.update(s_item)
                        new_list.append(new_item)
                    else:
                        new_list.append(item)
                new_args.append(type(a)(new_list))
            else:
                new_args.append(a)
        if skip:
            continue
        # extract kwargs
        new_kwargs = {}
        for k, v in kwargs.items():
            if isinstance(v, Node):
                if egraph.find(v.id) == egraph.find(n.id):
                    skip = True
                    break
                if depth >= max_depth:
                    new_v = ExtractedNode(
                        id=v.id,
                        name=v.name,
                        op=v.op,
                        args=[],
                        kwargs={},
                    )
                    new_v.type = v.type
                    cost = max(cost, 1)
                    temp_s.add(v.id)
                else:
                    new_v, cost_v, s_v = extract(v, egraph, depth + 1, max_depth)
                    cost = max(cost, cost_v)
                    temp_s.update(s_v)
                new_kwargs[k] = new_v
            elif isinstance(v, (list, tuple)):
                new_list = []
                for item in v:
                    if isinstance(item, Node):
                        if depth >= max_depth:
                            new_item = ExtractedNode(
                                id=item.id,
                                name=item.name,
                                op=item.op,
                                args=[],
                                kwargs={},
                            )
                            new_item.type = item.type
                            cost = max(cost, 1)
                            temp_s.add(item.id)
                        else:
                            new_item, cost_item, s_item = extract(
                                item, egraph, depth + 1, max_depth
                            )
                            cost = max(cost, cost_item)
                            temp_s.update(s_item)
                        new_list.append(new_item)
                    else:
                        new_list.append(item)
                new_kwargs[k] = type(v)(new_list)
            else:
                new_kwargs[k] = v
        if skip:
            continue
        if best_cost < cost:
            best_cost = cost
            best = ExtractedNode(
                id=n.id,
                name=n.name,
                op=n.op,
                args=new_args,
                kwargs=new_kwargs,
            )
            best.type = n.type
            s.update(temp_s)
            s.add(n.id)

    return best, best_cost, s
