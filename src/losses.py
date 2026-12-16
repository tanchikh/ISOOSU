"""
Функции потерь.

Заливка поля (extent):   BCE + Dice.
Межи (boundary):         BCE с повышенным весом межи + Dice
                         (межа занимает ~5-10% пикселей; без веса сеть
                         выгоднее всего «не видеть» её вовсе).
Согласованность (своя часть работы) - связывает две головы двумя правилами:
  1) край заливки должен лежать на предсказанной меже
     (штраф за край заливки, рядом с которым сеть межи не видит);
  2) межа не должна проходить посреди сплошного поля
     (штраф за межу там, где вокруг на 5x5 пикселей уверенная заливка).
"""
import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1.0):
    """1 - Dice по каждому снимку, среднее по батчу."""
    p = torch.sigmoid(logits.float())
    t = target.float()
    inter = (p * t).sum(dim=(1, 2, 3))
    denom = p.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (denom + eps)).mean()


def soft_edges(p, k=3):
    """«Мягкий» морфологический градиент: максимум минус минимум в окне k x k.
    Около 1 на краю заливки, около 0 внутри поля и снаружи."""
    mx = F.max_pool2d(p, k, stride=1, padding=k // 2)
    mn = -F.max_pool2d(-p, k, stride=1, padding=k // 2)
    return mx - mn


def consistency_loss(ext_logits, bnd_logits):
    pe = torch.sigmoid(ext_logits.float())
    pb = torch.sigmoid(bnd_logits.float())
    edge = soft_edges(pe, 3)
    near_boundary = F.max_pool2d(pb, 5, stride=1, padding=2)        # межа в радиусе 2 пикселей
    solid_field = -F.max_pool2d(-pe, 5, stride=1, padding=2)        # уверенная заливка вокруг
    rule1 = (edge * (1 - near_boundary)).mean()
    rule2 = (pb * solid_field).mean()
    return rule1 + rule2


class FieldLoss(torch.nn.Module):
    def __init__(self, boundary_head=True, consistency=0.0, boundary_pos_weight=3.0,
                 boundary_weight=1.0):
        super().__init__()
        self.boundary_head = boundary_head
        self.consistency = consistency
        self.boundary_weight = boundary_weight
        self.register_buffer("pos_weight", torch.tensor([boundary_pos_weight]))

    def forward(self, out, extent, boundary):
        parts = {}
        ext = out["extent"].float()
        parts["extent"] = F.binary_cross_entropy_with_logits(ext, extent) + dice_loss(ext, extent)
        total = parts["extent"]
        if self.boundary_head:
            bnd = out["boundary"].float()
            parts["boundary"] = (F.binary_cross_entropy_with_logits(bnd, boundary,
                                                                     pos_weight=self.pos_weight)
                                 + dice_loss(bnd, boundary))
            total = total + self.boundary_weight * parts["boundary"]
            if self.consistency > 0:
                parts["consistency"] = consistency_loss(ext, bnd)
                total = total + self.consistency * parts["consistency"]
        parts["total"] = total
        return total, {k: float(v.detach()) for k, v in parts.items()}
