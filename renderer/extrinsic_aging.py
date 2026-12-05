"""Deterministic optical scenario contract shared with lib/extrinsic-aging.ts."""

import math
from dataclasses import dataclass


PRESETS = ((0., 0., 0.), (.35, -.15, .10), (.28, .45, .05), (-.20, .35, .18), (.32, .25, .14))
RECIPE = 1
CUTOFFS = (.015, .015, .018, .015)


@dataclass(frozen=True)
class Scenario:
    preset: int = 0
    uv: int = 0
    routine: int = 0


def sat(x):
    return min(1., max(0., x))


def clip(x):
    return min(1., max(-1., x))


def round_half_away(x):
    return (-1 if x < 0 else 1) * math.floor(abs(x) + .5)


def valid_scenario(scenario):
    return (type(scenario.preset) is int and 0 <= scenario.preset < len(PRESETS)
            and type(scenario.uv) is int and abs(scenario.uv) <= 1000
            and type(scenario.routine) is int and abs(scenario.routine) <= 1000)


def age_response(delta):
    h = sat(abs(delta) / 240)
    return (-1 if delta < 0 else 1) * h * h * (3 - 2 * h)


def compile_extrinsic(source, target, scenario):
    if (not valid_scenario(scenario) or type(source) is not int or type(target) is not int
            or not (144 <= source <= 1020 and 144 <= target <= 1020)):
        return None
    bu, bd, bv = PRESETS[scenario.preset]
    u, r = scenario.uv / 1000, scenario.routine / 1000
    U = clip(bu + .55 * u - .30 * r)
    D = clip(bd + .12 * u - .55 * r)
    V = clip(bv + .30 * U + .18 * D)
    A = age_response(target - source)
    return tuple(round_half_away(A * clip(value) * 32767)
                 for value in (.70 * U + .30 * D, U, V, -.32 * U - .48 * D + .20 * r))


def lentigines_spots():
    state = 0x434d4832

    def draw():
        nonlocal state
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        return (state + .5) / 4294967296

    return tuple((-.64 + 1.28 * draw(), -.62 + .86 * draw(), .018 + .027 * draw()) for _ in range(24))


def wrinkle_support(x, y):
    return (-.85 <= y <= -.32 and abs(x) <= .70 or -.42 <= y <= .04 and .47 <= abs(x) <= .87)


def spot_support(x, y):
    return (-.85 <= y <= -.32 and abs(x) <= .70 or -.25 <= y <= .38 and .24 <= abs(x) <= .83)


def malar(x, y):
    return math.exp(-((abs(x) - .52) / .22) ** 2 - ((y - .12) / .21) ** 2)


def reference_atlas(width, height, region, skin, hair):
    """Scalar reference for the packed RGBA8 atlas fixtures."""
    cx, cy, rx, ry = region
    atlas = bytearray(width * height * 4)
    spots = lentigines_spots()
    wrinkles = []
    for row in range(height):
        y = ((row + .5) / height - cy) / ry
        for column in range(width):
            x = ((column + .5) / width - cx) / rx
            offset = (row * width + column) * 4
            atlas[offset] = 128
            if not (0 < row < height - 1 and 0 < column < width - 1):
                continue
            nearby = [(row + dy) * width + column + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            if any(skin[4 * index] != 255 or hair[4 * index] for index in nearby):
                continue
            atlas[offset + 3] = 255
            atlas[offset + 2] = round_half_away(255 * malar(x, y))
            if wrinkle_support(x, y):
                wrinkles.append((offset, skin[offset + 1]))
            if spot_support(x, y):
                atlas[offset + 1] = round_half_away(255 * max(
                    math.exp(-((x - sx) / sigma) ** 2 - ((y - sy) / sigma) ** 2) for sx, sy, sigma in spots))
    if wrinkles:
        mean = sum(tick for _, tick in wrinkles) / len(wrinkles)
        extent = max(abs(tick - mean) for _, tick in wrinkles)
        if extent:
            for offset, tick in wrinkles:
                atlas[offset] = 128 + round_half_away(127 * ((tick - mean) / extent))
    return atlas


def compose_extrinsic(rgb, q, m, R, P, M, nx, ny, nz, light):
    if not m or q is None or not any(q) or not all(map(math.isfinite, (*rgb, *q, m, R, P, M, nx, ny, nz, light))):
        return rgb
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if not length:
        return rgb
    H = sat((nz + .18 * light * nx) / length) ** 6
    rgb = tuple(map(sat, rgb))
    L = .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]
    delta = []
    gain = 1.
    for i, (b, tint) in enumerate(zip(rgb, (1., -.24, -.565))):
        value = (.055 * m * q[0] * R * b - .060 * m * q[1] * P * b * (1.15 if i == 2 else 1.)
                 + .030 * m * q[2] * M * L * tint + .045 * m * q[3] * H * (1 - b))
        value = max(-.07, min(.07, value))
        delta.append(value)
        room = 1 - b if value > 0 else b
        if abs(value) > room:
            gain = min(gain, room / abs(value))
    return tuple(sat(b + gain * value) for b, value in zip(rgb, delta))
