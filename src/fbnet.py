"""
FB-UNet (Field-Boundary U-Net) - модель для выделения полей и межей.

Основа - U-Net с энкодером ResNet34, предобученным на ImageNet.
Поверх основы - изменения, каждое из которых включается флагом
(это нужно для сравнения вариантов, см. config.VARIANTS):

  boundary_head - вторая выходная голова: карта межей;
  attention     - механизм внимания на связях-мостах (Oktay и др., 2018);
  aspp          - многомасштабный контекст в центре сети (Chen и др., 2018);
  strip         - МЕЖЕВОЙ БЛОК: направленные полосовые свёртки под 0°, 45°,
                  90° и 135°. Межа - длинная тонкая почти прямая линия, и
                  квадратное ядро 3x3 видит её как обычную царапину. Полоса
                  длиной 9 пикселей вдоль линии собирает признаки межи по её
                  длине и игнорирует то, что лежит поперёк;
  feedback      - ОБРАТНАЯ СВЯЗЬ «граница -> заливка»: карта межей подаётся
                  в голову заливки и гасит её признаки на меже, чтобы
                  заливка соседних полей не перетекала через межу.

Согласованность двух голов задаётся функцией потерь (losses.py).

Проверка формы выходов (нужен PyTorch):  python -m src.fbnet
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import config


def conv_bn_relu(cin, cout, k=3, dilation=1):
    pad = dilation * (k // 2)
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


# ---------------------------------------------------------------------------
# Энкодер
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    """ResNet34 без классификатора. Отдаёт карты признаков пяти уровней."""

    channels = (64, 64, 128, 256, 512)

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet34(weights=weights)
        except AttributeError:                       # старые версии torchvision
            r = torchvision.models.resnet34(pretrained=pretrained)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)   # 1/2,  64 канала
        self.pool = r.maxpool
        self.layer1, self.layer2 = r.layer1, r.layer2         # 1/4, 1/8
        self.layer3, self.layer4 = r.layer3, r.layer4         # 1/16, 1/32

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return s0, s1, s2, s3, s4


# ---------------------------------------------------------------------------
# Известные блоки
# ---------------------------------------------------------------------------
class AttentionGate(nn.Module):
    """Механизм внимания на связи-мосте: из признаков энкодера пропускаются
    только те области, на которые указывает сигнал из глубины декодера."""

    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, g, x):
        a = F.relu(self.wg(g) + self.wx(x), inplace=True)
        return x * self.psi(a)        # коэффициент 0..1 на каждый пиксель


class ASPP(nn.Module):
    """Параллельные свёртки с разным шагом «прореживания» (dilation):
    сеть смотрит на снимок одновременно в нескольких масштабах."""

    def __init__(self, cin, cout, rates=(2, 4, 6)):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_bn_relu(cin, cout, 1)] + [conv_bn_relu(cin, cout, 3, r) for r in rates])
        # ветка глобального контекста: среднее по всему снимку
        # (без BatchNorm - на карте 1x1 он неустойчив при маленьком батче)
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                        nn.Conv2d(cin, cout, 1), nn.ReLU(inplace=True))
        self.project = conv_bn_relu(cout * (len(rates) + 2), cout, 1)

    def forward(self, x):
        size = x.shape[-2:]
        outs = [b(x) for b in self.branches]
        outs.append(F.interpolate(self.image_pool(x), size=size, mode="bilinear",
                                  align_corners=False))
        return self.project(torch.cat(outs, dim=1))


# ---------------------------------------------------------------------------
# Межевой блок (своя часть работы)
# ---------------------------------------------------------------------------
class DirectionalStripConv(nn.Module):
    """Свёртка k x k, у которой обучаются только веса вдоль одной линии.

    direction: "h" (0°), "v" (90°), "d45" (45°), "d135" (135°).
    Остальные веса ядра обнулены фиксированной маской, поэтому свёртка
    реагирует на структуры, вытянутые вдоль этого направления.
    Свёртка поканальная (groups=каналы): дешёвая даже на полном разрешении.
    """

    def __init__(self, channels, k=9, direction="h"):
        super().__init__()
        mask = torch.zeros(k, k)
        c = k // 2
        if direction == "h":
            mask[c, :] = 1
        elif direction == "v":
            mask[:, c] = 1
        elif direction == "d135":
            mask[torch.arange(k), torch.arange(k)] = 1
        elif direction == "d45":
            mask[torch.arange(k), torch.arange(k - 1, -1, -1)] = 1
        else:
            raise ValueError(direction)
        self.register_buffer("mask", mask.view(1, 1, k, k))
        self.weight = nn.Parameter(torch.randn(channels, 1, k, k) * (2.0 / k) ** 0.5)
        self.channels = channels
        self.k = k

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, padding=self.k // 2, groups=self.channels)


class StripBlock(nn.Module):
    """Межевой блок: четыре направленные свёртки + смешивание каналов
    + остаточная связь (если блок бесполезен, он может «выключиться»)."""

    def __init__(self, channels, k=9):
        super().__init__()
        self.dirs = nn.ModuleList(
            [DirectionalStripConv(channels, k, d) for d in ("h", "v", "d45", "d135")])
        self.bn = nn.BatchNorm2d(4 * channels)
        self.fuse = conv_bn_relu(5 * channels, channels, 1)

    def forward(self, x):
        y = torch.cat([conv(x) for conv in self.dirs], dim=1)
        y = F.relu(self.bn(y), inplace=True)
        return self.fuse(torch.cat([y, x], dim=1)) + x


# ---------------------------------------------------------------------------
# Декодер
# ---------------------------------------------------------------------------
class DecoderBlock(nn.Module):
    """Увеличение в 2 раза + связь-мост с энкодером (+ внимание) + 2 свёртки."""

    def __init__(self, cin, cskip, cout, attention=False):
        super().__init__()
        self.att = AttentionGate(cin, cskip, max(cskip // 2, 8)) if (attention and cskip) else None
        self.conv = nn.Sequential(conv_bn_relu(cin + cskip, cout), conv_bn_relu(cout, cout))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            if self.att is not None:
                skip = self.att(x, skip)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Модель целиком
# ---------------------------------------------------------------------------
class FBUNet(nn.Module):
    def __init__(self, boundary_head=True, attention=True, aspp=True, strip=True,
                 feedback=True, pretrained=True, **_):
        super().__init__()
        self.boundary_head = boundary_head
        self.feedback = feedback and boundary_head

        self.encoder = Encoder(pretrained)
        center_ch = 256 if aspp else 512
        self.center = ASPP(512, center_ch) if aspp else nn.Identity()

        self.dec4 = DecoderBlock(center_ch, 256, 256, attention)   # 1/16
        self.dec3 = DecoderBlock(256, 128, 128, attention)         # 1/8
        self.dec2 = DecoderBlock(128, 64, 64, attention)           # 1/4
        self.dec1 = DecoderBlock(64, 64, 32, attention)            # 1/2
        self.dec0 = DecoderBlock(32, 0, 16)                        # 1/1

        if boundary_head:
            # ветка межей работает на 1/2 разрешения: полоса 9 пикселей
            # здесь покрывает 18 пикселей (18 м) исходного снимка
            self.bnd_block = StripBlock(32, k=9) if strip else conv_bn_relu(32, 32)
            self.bnd_fuse = conv_bn_relu(32 + 16, 32)
            self.bnd_out = nn.Conv2d(32, 1, 1)
            # стартовая вероятность межи ~8% (её доля в данных): обучение устойчивее
            nn.init.constant_(self.bnd_out.bias, -2.44)

        if self.feedback:
            self.ext_fuse = conv_bn_relu(16 + 1, 16)
        self.ext_out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        s0, s1, s2, s3, s4 = self.encoder(x)
        c = self.center(s4)
        d4 = self.dec4(c, s3)
        d3 = self.dec3(d4, s2)
        d2 = self.dec2(d3, s1)
        d1 = self.dec1(d2, s0)
        d0 = self.dec0(d1)

        out = {}
        if self.boundary_head:
            b = self.bnd_block(d1)
            b = F.interpolate(b, size=d0.shape[-2:], mode="bilinear", align_corners=False)
            b = self.bnd_fuse(torch.cat([b, d0], dim=1))
            out["boundary"] = self.bnd_out(b)

        if self.feedback:
            p = torch.sigmoid(out["boundary"])
            e = self.ext_fuse(torch.cat([d0 * (1 - p), p], dim=1))   # гасим заливку на меже
            out["extent"] = self.ext_out(e)
        else:
            out["extent"] = self.ext_out(d0)

        # страховка: при размере входа, не кратном 2, выход может отличаться
        # на 1 пиксель - приводим к размеру входа
        if out["extent"].shape[-2:] != x.shape[-2:]:
            out = {k: F.interpolate(v, size=x.shape[-2:], mode="bilinear", align_corners=False)
                   for k, v in out.items()}
        return out


def build_model(variant=config.DEFAULT_VARIANT, pretrained=True):
    flags = dict(config.VARIANTS[variant])
    flags.pop("title", None)
    flags.pop("consistency", None)
    return FBUNet(pretrained=pretrained, **flags)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _self_test():
    """Проверка формы выходов всех вариантов (без загрузки весов ImageNet)."""
    print("Проверка моделей\n")
    x = torch.randn(2, 3, 384, 384)
    ok = True
    for name in config.VARIANTS:
        m = build_model(name, pretrained=False).eval()
        with torch.no_grad():
            out = m(x)
        shapes = {k: tuple(v.shape) for k, v in out.items()}
        good = all(v == (2, 1, 384, 384) for v in shapes.values())
        good &= ("boundary" in out) == config.VARIANTS[name]["boundary_head"]
        ok &= good
        print(f"  {'OK ' if good else 'ОШИБКА'} {name:16s} параметров {count_parameters(m):>11,}  {shapes}")
    # маски направленных свёрток: ровно k ненулевых весов вдоль нужной линии
    for d in ("h", "v", "d45", "d135"):
        conv = DirectionalStripConv(4, 9, d)
        nz = int(conv.mask.sum())
        ok &= nz == 9
        print(f"  маска {d:5s}: ненулевых весов {nz} (ожидалось 9)")
    # нечётный размер входа (не кратен 32) тоже должен работать
    with torch.no_grad():
        out = build_model(config.DEFAULT_VARIANT, pretrained=False).eval()(torch.randn(1, 3, 300, 340))
    good = out["extent"].shape[-2:] == (300, 340)
    print(f"  {'OK ' if good else 'ОШИБКА'} вход 300x340 -> выход {tuple(out['extent'].shape[-2:])}")
    print("\nПроверка пройдена." if ok and good else "\nПроверка НЕ пройдена.")
    return ok and good


if __name__ == "__main__":
    _self_test()