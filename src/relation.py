import enum
import math
import torch


class Relation(enum.Enum):
    Equal = 0
    Reshape = 1
    Tranpose = 2
    UnRelated = 3


def try_relate(a, b, atol=1e-1, rtol=1e-1) -> Relation:
    """Deep equality that understands tensors, placeholders, scalars and simple containers.

    Treats shapes that differ only by leading singleton dims as equivalent (e.g. [1,4,5] ~= [4,5]).
    """
    if a is None or b is None:
        return Relation.UnRelated
    # exact same object
    if a is b:
        return Relation.Equal

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        a = a.float()
        b = b.float()
        sa = tuple(a.shape)
        sb = tuple(b.shape)
        if sa == sb:
            if torch.allclose(a, b, atol=atol, rtol=rtol):
                return Relation.Equal
            else:
                return Relation.UnRelated
        if a.numel() == b.numel():
            a = a.reshape_as(b)
            if torch.allclose(a, b, atol=atol, rtol=rtol):
                # TODO: distinguish reshape and transpose
                return Relation.Equal
                return Relation.Reshape
            else:
                return Relation.UnRelated

    # scalar numbers
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # use isclose for floats
        if isinstance(a, float) or isinstance(b, float):
            return (
                Relation.Equal
                if math.isclose(float(a), float(b))
                else Relation.UnRelated
            )
        return Relation.Equal if a == b else Relation.UnRelated
    if isinstance(a, bool) or isinstance(b, bool):
        return Relation.Equal if a == b else Relation.UnRelated
    if (
        isinstance(a, (list, tuple))
        and isinstance(b, (list, tuple))
        and len(a) == len(b)
    ):
        # all elements must same
        relations = [try_relate(x, y, atol=atol, rtol=rtol) for x, y in zip(a, b)]
        if len(set(relations)) == 1:
            return relations[0]
        else:
            return Relation.UnRelated
    return Relation.UnRelated
