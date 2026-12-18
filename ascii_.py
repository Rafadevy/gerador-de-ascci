#!/usr/bin/env python3
"""Gera vídeos ASCII a partir de uma imagem, vídeo ou pasta de entrada."""

import argparse
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import repeat

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

# ------------------------------------------------------------- tempo
BPM = 125
BEAT = 60.0 / BPM
BAR = BEAT * 4
LOOP = BEAT * 16  # ciclo do ponto de fuga: 4 compassos
TAU = 2 * math.pi

# -------------------------------------------------------- constantes
K = 62  # linhas por unidade de inclinação ("lines 62")
SPEED = 120.0  # px/s com que as ondas correm pelas linhas
HORIZON = 0.175
HL_START, HL_RATE = 70.0, 13.2  # linha acesa no painel: início e linhas por compasso
RAMP = " .'`^\",:;Il!i~+_-?][}{1)(|tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
VIDEO_CELL_W, VIDEO_CELL_H = 8, 12
HEART_REF_W, HEART_REF_H = 1074, 1344
HEART_CX, HEART_CY, HEART_RADIUS = 530, 538, 148
HEART_BOUNDS = (230, 70, 830, 925)
TEAR_ORIGIN = (0.322, 0.545)

# tela de referência em px (1080 x 1440 de arte; painel ocupa 30% da saída)
CANVAS_W, CANVAS_H = 1080.0, 1440.0
PANEL_FRACTION = 0.30  # proporção fixa do painel inferior por padrão
PANEL_H = 776.0  # cabeçalho + 23 linhas de código
HEADER_H, LINE_H, ROWS_SHOWN, HL_ROW = 40.0, 32.0, 23, 9


# ----------------------------------------------------------- cores
def rgb(r, g, b):
    return np.array([r, g, b], dtype=float)


# Tons amostrados da capa em entrada/download.jpg.
COVER_BG = (18, 19, 13)
PURPLE = rgb(68, 47, 87) / 255
LILAC = rgb(172, 153, 181) / 255
RED = rgb(223, 45, 62) / 255
PINK = rgb(233, 78, 132) / 255
GOLD = rgb(232, 162, 49) / 255
LIGHT = np.array([-0.477, -0.572, 0.668])  # luz de cima, pela esquerda

PANEL_BG = (0, 0, 0)
HL_BG = (58, 26, 58)
HL_TEXT = (255, 200, 230)
NUM_COL = (95, 88, 115)
MARK_COL = (255, 120, 190)
HEADER_COL = (150, 140, 170)
TEXT_COL = (215, 210, 230)
HUD_COL = (232, 226, 240)
SYNTAX = {
    "comment": (120, 112, 140),
    "string": (170, 230, 190),
    "keyword": (255, 130, 200),
    "number": (255, 200, 130),
}

# -------------------------------------------------- realce de sintaxe
KEYWORDS = (
    "def|class|return|if|elif|else|for|in|while|import|from|as|with|lambda|"
    "not|and|or|is|None|True|False|try|except|pass|break|continue|global"
)
TOKEN_RE = re.compile(
    r"""(#.*$)|((?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'))|\b("""
    + KEYWORDS
    + r""")\b|\b(\d+(?:\.\d+)?)\b"""
)
KINDS = ["comment", "string", "keyword", "number"]


def tokens(line):
    """Quebra uma linha de código em trechos (texto, cor)."""
    out, pos = [], 0
    for m in TOKEN_RE.finditer(line):
        if m.start() > pos:
            out.append((line[pos : m.start()], TEXT_COL))
        kind = next(KINDS[i - 1] for i in range(1, 5) if m.group(i) is not None)
        out.append((m.group(0), SYNTAX[kind]))
        pos = m.end()
    if pos < len(line):
        out.append((line[pos:], TEXT_COL))
    return out


# ------------------------------------------------------------ fontes
FONT_FILES = [
    "DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]


def load_ttf(paths, size, fallback=None):
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    if fallback:
        return fallback(size)
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------- campo (numpy)
def load_font(size):
    return load_ttf(FONT_FILES, size)


def smooth(x):
    """Rampa suave (smoothstep) entre 0 e 1."""
    t_ = np.clip(x, 0.0, 1.0)
    return t_ * t_ * (3.0 - 2.0 * t_)


def loop_period(seconds, period):
    """Período mais próximo que completa um número inteiro de voltas."""
    return seconds / max(1, round(seconds / period))


def cycles(t, period, duration=None):
    """Em modo loop, ajusta cada frequência à quantidade inteira de voltas mais próxima."""
    if not duration:
        return t / period
    return (t / duration) * np.maximum(1, np.rint(duration / period))


def wiggle(n, flow, t=0, duration=None):
    """Ondulação de uma linha (n = índice). Cada linha tem fase e comprimento próprios."""
    h1 = np.mod(np.sin(n * 12.9898) * 43758.5453, 1.0)
    h2 = np.mod(np.sin(n * 78.233) * 12543.371, 1.0)
    wavelength = np.choose((h2 * 6).astype(int), [68.0, 75.0, 85.0, 100.0, 102.0, 150.0])
    p1 = flow / wavelength - cycles(t, wavelength / SPEED, duration)
    p2 = flow / (wavelength * 1.7) - cycles(t, wavelength * 1.7 / SPEED, duration)
    return np.sin(TAU * (p1 + h1)) + 0.45 * np.sin(TAU * (p2 + h2))


def kick_at(t):
    """Pulso que decai a cada batida; o primeiro tempo do compasso é mais forte."""
    beat = (t / BEAT) % 1.0
    accent = 1.5 if int(t / BEAT) % 4 == 0 else 1.0
    return 1 + 0.25 * math.exp(-beat * 3) * accent


def pulse_at(t):
    """Respiração lenta e contínua para o --pulso, sem batidas duplas."""
    return 1 + 0.22 * (0.5 + 0.5 * math.cos(TAU * t / 3.2))


def vanishing_point(t):
    """Ponto de fuga: fora da tela, acima e à esquerda, balançando devagar."""
    vx = CANVAS_W * (-0.49 + 0.04 * math.sin(TAU * t / LOOP))
    vy = CANVAS_H * -0.72
    return vx, vy


def ball_state(t):
    """Centro e raio fixos no enquadramento inicial, em pixels de referência."""
    bx, by = CANVAS_W * (2 / 3), CANVAS_H * 0.62
    depth = max((by - HORIZON * CANVAS_H) / (CANVAS_H * (1 - HORIZON)), 0.0)
    return bx, by, 40.0 + 100.0 * depth


def field(t, X, Y, duration=None):
    """Devolve w, s, wb, behind, distância d até a bola,
    sheen, along e a própria bola (bx, by, R)."""
    orbit = cycles(t, LOOP, duration)
    bars = cycles(t, BAR, duration)
    k = TAU * orbit
    VX, VY = vanishing_point(orbit * LOOP)
    bx, by, R = ball_state(t)

    w = (X - VX) / (Y - VY)
    w = w + 0.035 * ((Y - 300) / CANVAS_H) ** 2
    s = 1000 / (Y - VY)
    wb = (bx - VX) / (by - VY) + 0.035 * ((by - 300) / CANVAS_H) ** 2
    wb = (math.floor(wb * K) + 0.5) / K

    dx, dy = X - bx, Y - by
    d = np.hypot(dx, dy)
    ah = np.array([bx - VX, by - VY])
    ah = ah / np.hypot(*ah)
    along = dx * ah[0] + dy * ah[1]
    across = dx * ah[1] - dy * ah[0]
    r = np.hypot(along, across)

    # a bola empurra as linhas para fora do caminho
    kick = kick_at(bars * BAR if duration else t)
    reach = np.where(along < 0, r, np.hypot(across, along * 1.9))
    reach = np.maximum(reach, R)
    clear = across * (1 - (R / reach) ** 2)
    push = kick * 1.28 * (clear - across)

    # ondulação das linhas, com o índice vizinho misturado
    chan = 0.55 + 0.35 * smooth(along / 500.0)
    lane = (w - wb) * K - 0.5
    i = np.floor(lane)
    blend = smooth(lane - i)
    marble = wiggle(i, along, t, duration) * (1 - blend) + wiggle(i + 1, along, t, duration) * blend
    v = smooth((along + 30) / 80.0) * smooth((along * 0.45 + R * 0.7 - np.abs(across)) / 60.0)
    push = push + kick * 13 * v * marble * np.exp(-np.maximum(along - 250, 0) / 800.0)
    # A onda nasce junto à esfera e percorre o rastro em direção à borda.
    trail_phase = TAU * (along / 410.0 - bars)
    snake = 46 * np.sin(trail_phase) * smooth((along - R) / 180.0)
    w = w + push / (Y - VY)

    # brilho atrás da bola e oscilação lenta do campo inteiro
    behind = smooth(along / 30.0) * smooth(chan - np.abs((w - wb) * K - snake / (Y - VY) * K))
    ph = np.mod(np.sin(np.floor((w - wb) * K) * 45.164) * 24634.6345, 1.0)
    sheen_phase = along / 85 - cycles(t, 85 / SPEED, duration) + ph
    sheen = 1 + 0.22 * np.sin(TAU * sheen_phase) * smooth(along / 30.0)
    w = w + 0.0012 * np.sin(s * 40 + X / 300.0 - 2 * k)
    return w, s, wb, behind, d, sheen, along, (bx, by, R)


def P(v):
    return round(v)


@lru_cache(maxsize=128)
def glyph_mask(font, letter):
    left, top, right, bottom = font.getbbox(letter)
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), letter, font=font, fill=255)
    mask = mask.point([round(255 * (i / 255) ** 0.65) for i in range(256)])
    return mask, left, top


def label(d, xy, text, font, S):
    """Texto de cabeçalho com um fundo escuro atrás, para ficar legível sobre as linhas."""
    x, y = xy
    pad = max(2, P(4 * S))
    x0, y0, x1, y1 = d.textbbox((x, y), text, font=font)
    d.rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], fill=(0, 0, 0))
    d.text((x, y), text, font=font, fill=HUD_COL)


# ----------------------------------------------------- painel (PIL)
def draw_panel(img, y0, S, fonts, hl, src, filename=None):
    """Painel de baixo: o próprio arquivo, com a linha acesa na linha HL_ROW."""
    d = ImageDraw.Draw(img)
    W = img.width
    d.rectangle([0, y0, W, img.height], fill=PANEL_BG)
    code = fonts["code"]
    d.text(
        (P(40 * S), P(y0 + 10 * S)),
        filename or pathlib.Path(__file__).name,
        font=code,
        fill=HEADER_COL,
    )
    top = hl - HL_ROW
    for j in range(ROWS_SHOWN):
        n = top + j
        y = P(y0 + (HEADER_H + j * LINE_H) * S)
        if not 0 <= n < len(src):
            continue
        if j == HL_ROW:
            d.rectangle([0, y, W, P(y + LINE_H * S)], fill=HL_BG)
            d.text((P(40 * S), y), ">", font=code, fill=MARK_COL)
        d.text((P(62 * S), y), f"{n + 1:>4}", font=code, fill=NUM_COL)
        x = 175 * S
        if j == HL_ROW:
            d.text((P(x), y), src[n], font=code, fill=HL_TEXT)
            continue
        for seg, colour in tokens(src[n]):
            d.text((P(x), y), seg, font=code, fill=colour)
            x += code.getlength(seg)


def panel_height(height):
    """Altura do painel em pixels, com arredondamento para a grade de saída."""
    return round(height * PANEL_FRACTION)


# ------------------------------------------------------------ saída
VIDEO_EXT = (".mp4", ".mov", ".mkv")


class Progress:
    def __init__(self, total):
        self.total = total
        self.start = self.last = time.monotonic()

    def update(self, count):
        now = time.monotonic()
        if count != self.total and now - self.last < 1:
            return
        self.last = now
        filled = min(20, 20 * count // self.total)
        eta = max(0, self.total - count) * (now - self.start) / count
        print(
            f"\r[{'#' * filled}{'-' * (20 - filled)}] {count}/{self.total} ETA {eta:.0f}s",
            file=sys.stderr,
            flush=True,
            end="\n" if count >= self.total or not sys.stderr.isatty() else "",
        )


@contextmanager
def decoder_input(source, fps):
    """Amostra a linha do tempo do WebP animado usando o decodificador do Pillow."""
    if source.suffix.lower() != ".webp":
        yield source
        return
    with Image.open(source) as image, tempfile.TemporaryDirectory() as tmp:
        if not image.is_animated:
            yield source
            return
        animation = pathlib.Path(tmp) / "animation.mkv"
        rate = fps or 30
        cmd = raw_encoder(image.width, image.height, rate) + ["-c:v", "ffv1", str(animation)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            elapsed = written = 0
            for index in range(image.n_frames):
                image.seek(index)
                pixels = image.convert("RGB").tobytes()
                elapsed += image.info.get("duration", 100)
                end = max(1, math.ceil(elapsed * rate / 1000))
                for _ in range(written, end):
                    proc.stdin.write(pixels)
                written = end
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        yield animation


def write_video(frames, path, fps, w, h):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        result = pathlib.Path(tmp) / path.name
        cmd = raw_encoder(w, h, fps) + video_codec(path, 18) + [str(result)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for img in frames:
                proc.stdin.write(img.tobytes())
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        result.replace(path)


class GorillazRemaster:
    """Restaura a matriz de caracteres do vídeo vertical de quatro retratos."""

    colors = ((80, 240, 219), (255, 173, 68), (255, 100, 158), (153, 141, 255))
    boxes = ((10, 0, 537, 465), (544, 0, 1071, 465),
             (10, 474, 537, 936), (544, 474, 1071, 936))

    def __init__(self):
        self.base = Image.new("RGB", (1080, 1920))
        draw = ImageDraw.Draw(self.base)
        self.src = pathlib.Path(__file__).read_text(encoding="utf8").splitlines()
        self.start = self.src.index("class GorillazRemaster:")
        self.fonts = {"code": load_font(16)}
        self.hud = load_font(19)
        self.tables = []
        for tint in self.colors:
            # Suprime o pedestal cinza e recupera os traços finos dos rostos.
            levels = (0, 24, 48, 105, 174, 255)
            table = [
                np.interp(np.arange(256), levels, (0, 0, channel * .22, channel * .72,
                          channel, channel + (255 - channel) * .53)).round().astype(int).tolist()
                for channel in tint
            ]
            self.tables.append(table)
        letters = {
            "G": (15, 16, 16, 23, 17, 17, 15), "O": (14, 17, 17, 17, 17, 17, 14),
            "R": (30, 17, 17, 30, 20, 18, 17), "I": (31, 4, 4, 4, 4, 4, 31),
            "L": (16, 16, 16, 16, 16, 16, 31), "A": (14, 17, 17, 31, 17, 17, 17),
            "Z": (31, 1, 2, 4, 8, 16, 31),
        }
        font = load_font(13)
        for i, letter in enumerate("GORILLAZ"):
            for y, bits in enumerate(letters[letter]):
                for x in range(5):
                    if bits & (16 >> x):
                        draw.text((211 + 84 * i + 14 * x, 33 + y * 12), "##",
                                  font=font, fill=(240, 246, 255))
        draw.text((540, 1264), "D E M O N   D A Y S", font=load_font(33),
                  anchor="mm", fill=(236, 241, 252))

    def colorize(self, raw):
        # Separação pelos espaços entre os caracteres, sem rasterizar de novo o ASCII.
        gray = Image.frombytes("L", (1080, 936), raw)
        art = Image.new("RGB", (1080, 1056))
        for i, (box, table) in enumerate(zip(self.boxes, self.tables)):
            tile = gray.crop(box).resize((520, 520), Image.Resampling.LANCZOS)
            tile = tile.filter(ImageFilter.UnsharpMask(radius=.9, percent=60, threshold=9))
            ink = Image.merge("RGB", tuple(tile.point(channel) for channel in table))
            art.paste(ink, (12 + (i % 2) * 536, (i // 2) * 536))
        halo = art.resize((270, 264), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(2))
        glow = halo.point([round(n * .24) for n in range(256)] * 3)
        return ImageChops.screen(art, glow.resize(art.size, Image.Resampling.BILINEAR))

    def render(self, raw, index):
        frame = self.base.copy()
        frame.paste(self.colorize(raw), (0, 148))
        phase = index / 461
        draw = ImageDraw.Draw(frame)
        beat = index * BPM // (30 * 60)
        draw.text((26, 50), f"{BPM} bpm", font=self.hud, fill=self.colors[0])
        draw.text((26, 78), f"bar {beat // 4 + 1}  beat {beat % 4 + 1}",
                  font=self.hud, fill=HUD_COL)
        draw.text((1054, 75), "gorillaz.in.motion", anchor="rm",
                  font=self.hud, fill=HUD_COL)
        for i in range(26):
            wave = math.sin(TAU * (phase * 8 - i / 14))
            height = round(1 + (wave + 1) * (1.5 + math.cos(TAU * (phase * 4 + i / 10))))
            for j in range(height):
                for x in (326 - i * 10, 748 + i * 10):
                    draw.rectangle((x, 1262 - j * 6, x + 5, 1265 + j * 6), self.colors[i // 7])
        hl = self.start + round(39 * (1 - math.cos(TAU * phase)))
        draw_panel(frame, 1344, 576 / PANEL_H, self.fonts, hl, self.src)
        return frame

    def frames(self, source):
        cmd = ["ffmpeg", "-v", "error", "-i", str(source), "-vf", "crop=1080:936:0:146",
               "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
            for i in range(461):
                raw = reader.stdout.read(1080 * 936)
                if len(raw) != 1080 * 936:
                    raise ValueError("Quadro incompleto no vídeo de referência.")
                yield self.render(raw, i)
            reader.stdout.close()
        if reader.returncode:
            raise subprocess.CalledProcessError(reader.returncode, cmd)


def prepare_heart_plate(source, destination):
    """Reconstitui o fundo azul do retrato da mão antes de inserir a malha."""
    with Image.open(source) as image:
        plate = np.array(image.convert("RGB"))
    h, w = plate.shape[:2]
    # Contorno inferior passa pela ponta do polegar; medidas na referência HEART_REF_W×HEART_REF_H.
    x = np.arange(w) * HEART_REF_W / w
    limit = np.interp(x, [330, 440, 465, 532, 575, 720], [755, 785, 788, 800, 793, 779])
    blend = smooth(np.minimum(x - 306, 747 - x) / 33)
    rng = np.random.default_rng(2512)
    for i in range(round(h * 0.60)):
        y = HEART_REF_H * i / h
        alpha = (blend * smooth((limit - y) / 8) * smooth((y - 121) / 25))[:, None]
        left = plate[i, round(0.235 * w) : round(0.278 * w)].mean(axis=0)
        right = plate[i, round(0.72 * w) : round(0.76 * w)].mean(axis=0)
        fill = left + (right - left) * ((x - 275) / 520)[:, None]
        fill += rng.normal(0, 2, (w, 1))
        plate[i] = np.clip(plate[i] * (1 - alpha) + fill * alpha, 0, 255)
    # Reconstrói a pequena área do polegar originalmente encoberta pela ponta.
    yy, xx = np.ogrid[:h, :w]
    patch = smooth(
        (1 - ((xx * HEART_REF_W / w - 524) / 77) ** 2 - ((yy * HEART_REF_H / h - 804) / 31) ** 2)
        * 2
    )
    shift = round(34 * h / HEART_REF_H)
    if shift:
        a = patch[:-shift, :, None].astype(np.float32)
        plate[:-shift] = plate[:-shift] * (1 - a) + plate[shift:] * a
    Image.fromarray(plate).save(destination)


class Heart3D:
    """Superfície paramétrica fechada, com normais, perspectiva e profundidade por glifo."""

    def __init__(
        self,
        width,
        seconds,
        rotations,
        levitation,
        heartbeat,
        fire,
        sparks,
        clock,
        intensity,
        cw,
        ch,
        background,
    ):
        self.rotations, self.levitation = rotations, levitation
        self.heartbeat, self.fire, self.sparks = heartbeat, fire, sparks
        self.beats = max(1, round(seconds * 1.12))
        self.bobs = max(1, round(seconds / 4))
        self.burns = max(1, round(seconds / 1.8))
        self.clock = clock
        self.intensity = intensity
        self.cw, self.ch, self.background = cw, ch, background
        self.dx, self.dy = cw * HEART_REF_W / width, ch * HEART_REF_W / width
        left, top, right, bottom = HEART_BOUNDS
        self.left, self.top = int(left / self.dx), int(top / self.dy)
        self.rows = math.ceil(bottom / self.dy) - self.top
        self.cols = math.ceil(right / self.dx) - self.left
        iy, ix = np.indices((self.rows, self.cols), dtype=np.float32)
        self.x = (ix + self.left + 0.5) * self.dx - HEART_CX
        self.y = (iy + self.top + 0.5) * self.dy
        self.reflection = np.exp(-(((self.x - 25) / 124) ** 2) - ((self.y - 850) / 59) ** 2)
        self.atlas = video_glyph_atlas(" .:;+=xo%#@*", cw, ch, 2)

        # A esfera é estreitada na base; o sulco entre os lobos acompanha o giro.
        v, u = np.mgrid[-1.57:1.57:154j, 0:TAU:280j].astype(np.float32)
        x, y, z = np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)
        taper = 1 - 0.48 * np.maximum(-y, 0)
        shape = np.stack(
            (x * taper, 0.94 * y + 0.72 * (x * x + 0.001) ** 0.33 - 0.33, 0.53 * z * taper)
        )
        dv, du = np.gradient(shape, axis=(1, 2))
        normal = np.cross(dv, du, axis=0)
        normal /= np.maximum(1e-9, np.linalg.norm(normal, axis=0))
        self.xyz = shape.reshape(3, -1)
        self.normals = normal.reshape(3, -1)
        rng = np.random.default_rng(419)
        self.seeds = rng.random((48, 4))
        self.texture = rng.random(self.x.shape)

    def project(self, angle, cy, radius):
        c, s = math.cos(angle), math.sin(angle)
        x, y, z = self.xyz
        depth = z * c - x * s
        scale = radius / (1 - 0.14 * depth)
        px = ((HEART_CX + (x * c + z * s) * scale) / self.dx).astype(int) - self.left
        py = ((cy - y * scale) / self.dy).astype(int) - self.top
        # O índice desempata amostras da mesma célula sem ordenar toda a malha.
        key = (depth * 100000).astype(np.int64) * len(x) + np.arange(len(x))
        buffer = np.full(self.x.shape, -(10**12), np.int64)
        valid = (px >= 0) & (px < self.cols) & (py >= 0) & (py < self.rows)
        np.maximum.at(buffer, (py[valid], px[valid]), key[valid])
        mask = buffer != -(10**12)
        point = buffer[mask] % len(x)
        nx, ny, nz = self.normals[:, point]
        nx, nz = nx * c + nz * s, nz * c - nx * s
        diffuse = np.clip(0.49 * nx + 0.65 * ny + 0.58 * nz, 0, 1)
        spec = np.clip(0.33 * nx + 0.40 * ny + 0.854 * nz, 0, 1) ** 42
        rim = (1 - np.clip(nz, 0, 1)) ** 2
        ruby = np.stack(
            (
                167 + 120 * diffuse + 145 * rim,
                10 + 35 * diffuse + 100 * rim,
                39 + 26 * diffuse + 6 * rim,
            ),
            axis=1,
        )
        ruby += spec[:, None] * [205, 225, 199]
        return mask, np.clip(ruby, 0, 255), diffuse, spec, rim

    def apply(self, art, t):
        phase = TAU * t
        beat = (t * self.beats) % 1
        pulse = (
            (
                math.exp(-(((beat - 0.23) / 0.081) ** 2))
                + 0.55 * math.exp(-(((beat - 0.47) / 0.09) ** 2))
            )
            if self.heartbeat
            else 0
        )
        cy = HEART_CY + 30 * self.levitation * math.sin(self.bobs * phase)
        radius = HEART_RADIUS * (1 + 0.047 * pulse)
        mask, ruby, diffuse, spec, rim = self.project(phase * self.rotations, cy, radius)
        color = np.zeros((*mask.shape, 3), dtype=np.float32)
        glyph = np.zeros_like(mask, dtype=int)
        if self.fire:
            # A base da chama segue a silhueta projetada; a convecção sobe no eixo da tela.
            extent = np.max(abs(self.x[mask]), initial=0) + 12
            p = self.burns * phase
            h = (cy - self.y) / 340
            x = self.x + (7 + 21 * np.clip(h, 0, 1)) * np.sin(self.y * 0.038 + p)
            noise = (
                0.15 * np.sin(x * 0.074 + self.y * 0.025 + p)
                + 0.11 * np.sin(x * 0.139 - self.y * 0.053 - 2 * p)
                + 0.07 * np.cos(x * 0.23 + self.y * 0.084 + 3 * p)
                + 0.09 * (self.texture - 0.5)
            )
            if self.clock:
                w, _, _, _, _, sheen, along, _ = field(
                    self.clock * t, self.x + 720, self.y + 700, self.clock
                )
                noise += self.intensity * (
                    0.105 * np.sin(TAU * (w * 11 + along / 240) + 2 * p) + 0.22 * (sheen - 1)
                )
            heat = np.clip((1.01 - h - (x / extent) ** 2 + noise) * 1.7, 0, 1)
            heat *= smooth((h + 0.23 - 0.28 * (x / extent) ** 2 + noise * 0.21) / 0.35) * smooth(
                1.4 - np.abs(x / extent)
            )
            color[:] = np.stack(
                (np.minimum(255, heat * 720), 243 * heat**1.4, 111 * heat**4), axis=2
            )
            glyph[:] = np.rint(heat * 10).astype(int)
        color[mask] = ruby
        glyph[mask] = np.clip(np.rint(5 + 4 * diffuse + 5 * rim + 3 * spec), 5, 10)
        if self.sparks:
            for seed, offset, speed, drift in self.seeds:
                age = (seed + t * (self.burns + round(speed * 3))) % 1
                ix = (
                    int(
                        (
                            HEART_CX
                            + (offset - 0.5) * 292
                            + age * 56 * math.sin(phase * 4 + drift * TAU)
                        )
                        / self.dx
                    )
                    - self.left
                )
                iy = int((cy - 120 - 355 * age) / self.dy) - self.top
                if (
                    0 <= iy < self.rows
                    and 0 <= ix < self.cols
                    and not mask[iy, ix]
                    and not glyph[iy, ix]
                ):
                    glyph[iy, ix] = 11 if speed > 0.72 else 2
                    color[iy, ix] = np.array([255, 170, 45]) * math.sin(math.pi * age)

        # A malha só escolhe o símbolo e sua cor. Os espaços ficam sem emissão.
        size = self.cols * self.cw, self.rows * self.ch
        origin = self.left * self.cw, self.top * self.ch
        pixels = compose_video_glyphs(
            glyph,
            self.atlas,
            color.astype(np.uint8),
            self.background,
            self.rows,
            self.cols,
            self.cw,
            self.ch,
            2,
            *size,
        )
        if pulse > 0.001:
            # Aquece apenas os traços já presentes na mão.
            region = art.crop((*origin, origin[0] + size[0], origin[1] + size[1]))
            light = Image.fromarray((self.reflection * pulse * 125).astype(np.uint8))
            light = ImageChops.multiply(light.resize(size), region.convert("L"))
            art.paste(
                ImageChops.screen(region, ImageOps.colorize(light, "black", "#ff8422")), origin
            )
        occupied = Image.fromarray((glyph != 0).astype(np.uint8) * 255)
        art.paste(pixels, origin, occupied.resize(size, Image.Resampling.NEAREST))


class EyeEcho:
    """Ecos dourados centrados no olho suspenso acima da mão."""

    def __init__(self, width, height, cols, rows):
        self.size = (width, height)
        x = (np.arange(cols) + 0.5) / cols - 0.228
        y = ((np.arange(rows)[:, None] + 0.5) / rows - 0.269) * height / width
        self.radius = np.hypot(x, y)
        self.falloff = np.exp(-2.8 * self.radius)
        self.iris = np.exp(-((x / 0.029) ** 2 + (y / 0.013) ** 2))
        self.spark = np.random.default_rng(51).uniform(0.55, 1, self.radius.shape)

    def light(self, progress):
        phase = (progress * 5) % 1
        pulse = (0.5 + 0.5 * math.cos(TAU * phase)) ** 5
        distance = (self.radius - 0.76 * phase + 0.38) % 0.76 - 0.38
        ring = np.exp(-((distance / 0.013) ** 2)) + 0.26 * np.exp(-((distance / 0.054) ** 2))
        return self.falloff * (
            (0.32 + 0.68 * pulse) * np.exp(-self.radius * 10) + ring * self.spark
        ) + self.iris * (0.8 + pulse)

    def apply(self, art, progress):
        glow = Image.fromarray(np.clip(self.light(progress) * 175, 0, 255).astype(np.uint8))
        mask = glow.resize(self.size, Image.Resampling.BILINEAR)
        # A crista acende sobretudo os traços dos glifos e deixa a sombra respirar.
        mask = ImageChops.multiply(mask, art.convert("L").point(lambda x: 85 + x * 0.66))
        gold = ImageOps.colorize(mask, "black", "#fff2a3", mid="#f48424", midpoint=105)
        return ImageChops.screen(art, gold)


def draw_star_rain(image, stars, t, seconds=19):
    """Estrelas de quatro pontas com um rastro curto acima da queda."""
    w, h = image.size
    scale = min(w, h) / 720
    draw = ImageDraw.Draw(image, "RGBA")
    for start_x, start_y, depth in stars:
        radius = max(1, round((1.4 + 2.4 * depth) * scale))
        tail = 4 * radius
        speed = (0.18 + 0.35 * depth) * h
        span = h + 2 * tail
        fall = (start_y + (t % seconds) / loop_period(seconds, span / speed)) % 1
        x = round((start_x * w + 0.09 * fall * span) % (w + 2 * radius)) - radius
        y = round(fall * span) - tail
        alpha = round(135 + 100 * depth)
        draw.line(
            (x - radius, y - tail, x, y),
            fill=(210, 190, 245, alpha // 3),
            width=max(1, radius // 2),
        )
        draw.polygon(
            [
                (x, y - radius * 2),
                (x + 1, y - 1),
                (x + radius, y),
                (x + 1, y + 1),
                (x, y + radius * 2),
                (x - 1, y + 1),
                (x - radius, y),
                (x - 1, y - 1),
            ],
            fill=(251, 243, 255, alpha),
        )


def draw_diamond_pave(image, t):
    """Pedras fixas em fileiras alternadas; só o reflexo percorre as facetas."""
    w, h = image.size
    spacing = max(12, round(min(w, h) / 28))
    draw = ImageDraw.Draw(image, "RGBA")
    for row, y in enumerate(range(spacing // 2, h, spacing)):
        start = spacing // 4 + (row % 2) * (spacing // 2)
        for col, x in enumerate(range(start, w, spacing)):
            phase = TAU * (t / 3.8 - x / w - 0.45 * y / h)
            glint = ((1 + math.cos(phase + 0.6 * math.sin(row * 7 + col * 3))) / 2) ** 10
            radius = max(2, round(spacing * (0.14 + 0.04 * math.cos(row + col))))
            left, top = (x - radius, y), (x, y - radius)
            right, bottom = (x + radius, y), (x, y + radius)
            center = (x, y)
            draw.polygon([left, top, center], fill=(223, 245, 255, round(80 + 160 * glint)))
            draw.polygon([top, right, center], fill=(167, 184, 235, 110))
            draw.polygon([right, bottom, center], fill=(245, 215, 252, round(65 + 110 * glint)))
            draw.polygon([bottom, left, center], fill=(84, 83, 120, 115))
            if glint > 0.65:
                reach = round(radius * (1 + glint))
                shine = (255, 255, 255, round(220 * (glint - 0.65) / 0.35))
                draw.line((x - reach, y, x + reach, y), fill=shine)
                draw.line((x, y - reach, x, y + reach), fill=shine)


def draw_comets(image, progress):
    """Órbitas inclinadas ao redor da esfera da capa, com caudas que se dissipam."""
    draw = ImageDraw.Draw(image, "RGBA")
    w, h = image.size
    unit = min(w, h)
    cx, cy = 0.54 * w, 0.64 * h
    fade = min(1.0, progress * 14, (1 - progress) * 14)
    for i, tint in enumerate(((255, 195, 87), (207, 172, 255), (255, 121, 160))):
        tilt = -0.55 + 0.33 * i
        for j in range(34):
            phase = TAU * ((2 + i) * progress + i / 3) - (33 - j) * 0.023
            x = (0.18 + 0.04 * i) * math.cos(phase)
            y = 0.066 * math.sin(phase)
            if y < 0 and x * x + y * y < 0.12**2:
                continue
            px = cx + unit * (x * math.cos(tilt) - y * math.sin(tilt))
            py = cy + unit * (x * math.sin(tilt) + y * math.cos(tilt))
            strength = (j / 33) ** 2 * fade
            r = max(0.6, unit * 0.0025 * strength)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(*tint, round(235 * strength)))
            if j == 33:
                ray = 3 * r
                highlight = (255, 245, 224, round(230 * fade))
                draw.line((px - ray, py, px + ray, py), fill=highlight)
                draw.line((px, py - ray, px, py + ray), fill=highlight)


def fold_print(art, progress):
    """Lâminas giram em sequência: a frente é a capa, o verso é uma gravura."""
    if progress <= 0.04 or progress >= 0.96:
        return art
    w, h = art.size
    leaves = min(28, h)
    paper = ImageOps.colorize(art.convert("L"), black="#efca92", mid="#a34465", white="#211938")
    result = Image.new("RGB", art.size, (18, 12, 29))
    for i in range(leaves):
        pos = i / max(1, leaves - 1)
        # A primeira virada desce em cascata; a volta se abre do meio para as bordas.
        forward = smooth((progress - 0.04 - 0.34 * pos) / 0.13)
        back = smooth((progress - 0.55 - 0.28 * abs(2 * pos - 1)) / 0.13)
        angle = math.pi * (forward + back)
        depth = abs(math.cos(angle))
        top, bottom = round(h * i / leaves), round(h * (i + 1) / leaves)
        surface = art if math.cos(angle) >= 0 else paper
        strip = surface.crop((0, top, w, bottom))
        thickness = max(1, round((bottom - top) * depth))
        y = (top + bottom - thickness) // 2
        if thickness < bottom - top:
            strip = strip.resize((w, thickness), Image.Resampling.LANCZOS)
            strip = Image.blend(
                Image.new("RGB", strip.size, (27, 15, 42)), strip, 0.45 + 0.55 * depth
            )
        result.paste(strip, (0, y))
    return result


def vhs_frame(art, t, frame_index, seconds=19, total_frames=570):
    """Desalinhamento de cor, linhas de varredura e uma faixa móvel de tracking."""
    pixels = np.array(art)
    h, w = pixels.shape[:2]
    shift = min(w - 1, max(1, round(w / 600)))
    if shift:
        pixels[:, shift:, 0] = pixels[:, :-shift, 0].copy()
        pixels[:, :-shift, 2] = pixels[:, shift:, 2].copy()
    t %= seconds
    band = (t / loop_period(seconds, 5.2)) % 1.0
    row = np.arange(h)
    distance = (row / h - band + 0.5) % 1 - 0.5
    tracking = np.exp(-((distance / 0.014) ** 2))
    phase = TAU * t / loop_period(seconds, TAU / 21)
    jitter = np.rint(tracking * np.sin(row * 0.3 + phase) * shift * 2).astype(int)
    for y in np.flatnonzero(jitter):
        offset = jitter[y]
        pixels[y] = pixels[y, np.clip(np.arange(w) - offset, 0, w - 1)]
    noise = np.random.default_rng(frame_index % total_frames).normal(0, 0.012, h)
    gain = 1 - 0.08 * (row % 3 == 2) + 0.09 * tracking + noise
    return Image.fromarray(
        np.clip(pixels * gain.astype(np.float32)[:, None, None], 0, 255).astype(np.uint8)
    )


def blur_cells(a, radius):
    """Desfoque gaussiano barato numa grade de células (valores 0..1)."""
    img = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=float) / 255.0


def background_tone(rgb):
    """Cor mediana da faixa de cima do quadro: o fundo da cena."""
    rows = rgb.shape[0]
    return np.median(rgb[: max(2, int(0.15 * rows))].reshape(-1, 3), axis=0)


def depth_field(rgb):
    """Altura aproximada sem modelo 3D: o que destoa do fundo (a faixa de cima) está perto."""
    rows, cols = rgb.shape[:2]
    back = background_tone(rgb)
    height = np.linalg.norm(rgb - back, axis=2)
    height /= max(float(np.percentile(height, 96)), 1e-3)
    height = blur_cells(np.clip(height, 0, 1), 4)
    height /= max(float(height.max()), 1e-3)
    yy = np.linspace(0, 1, rows)[:, None]
    xx = np.linspace(0, 1, cols)[None, :]
    # o que encosta na borda do quadro recua um pouco, como numa lente
    return height * (1 - 0.25 * np.clip((xx - 0.5) ** 2 + (yy - 0.5) ** 2, 0, 1) * 2)


def warp_cells(tiles, shift_x, shift_y):
    """Reamostra a grade deslocada célula a célula (paralaxe), com interpolação linear."""
    rows, cols = tiles.shape[:2]
    x = np.clip(np.arange(cols)[None, :] + shift_x, 0, cols - 1)
    y = np.clip(np.arange(rows)[:, None] + shift_y, 0, rows - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx = (x - x0)[..., None, None]
    fy = (y - y0)[..., None, None]
    top = tiles[y0, x0] * (1 - fx) + tiles[y0, x1] * fx
    bottom = tiles[y1, x0] * (1 - fx) + tiles[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


class Relief:
    """Geometria compartilhada pelos geradores, calculada uma vez por foto."""

    def __init__(self, tiles):
        rows, cols = tiles.shape[:2]
        self.x, self.y = np.meshgrid(
            (np.arange(cols) + 0.5) * CANVAS_W / cols, (np.arange(rows) + 0.5) * CANVAS_H / rows
        )
        light = tiles.mean(axis=2) @ np.array([0.2126, 0.7152, 0.0722]) / 255
        relief = blur_cells(light, 2)
        gy = np.gradient(relief, axis=0) if rows > 1 else np.zeros_like(light)
        gx = np.gradient(relief, axis=1) if cols > 1 else np.zeros_like(light)
        # Menos deslocamento nas bordas fortes, mais nos tons suaves.
        mobility = 1 / (1 + 12 * np.hypot(gx, gy))
        self.dx = cols * 0.012 * mobility
        self.dy = rows * 0.009 * mobility
        self.relief, self.gx, self.gy = relief, gx, gy

    def move(self, tiles, dx, dy, gain, intensity):
        moved = warp_cells(tiles, dx * intensity, dy * intensity)
        gain = np.maximum(0, 1 + intensity * (gain - 1))
        gain = np.minimum(gain, 255 / np.maximum(1, moved.max(axis=(2, 3))))
        return moved * gain[..., None, None]


class ImageField(Relief):
    """Usa a foto como relevo para as correntes do gerador."""

    def __init__(self, tiles):
        super().__init__(tiles)
        w, _, _, _, _, _, along, _ = field(0, self.x, self.y)
        self.flow = TAU * (along / 750 + 0.55 * self.relief)
        self.ridges = TAU * (w * 8 + 1.4 * self.relief)

    def sample(self, tiles, progress, intensity=1):
        phase = TAU * progress
        wave = np.sin(self.flow - 2 * phase)
        cross = np.cos(self.ridges + phase)
        crest = (0.5 + 0.5 * np.cos(self.ridges + wave - 3 * phase)) ** 4
        gain = 0.88 + 0.18 * wave + 0.65 * crest
        return self.move(tiles, self.dx * wave, self.dy * cross, gain, intensity)


class DynamicImageField(Relief):
    """Reavalia o campo de ascii_ no relógio musical do clipe."""

    def sample(self, tiles, now, seconds, intensity=1, bpm=BPM, loop=False, speed=1):
        phase = TAU * now / seconds * (max(1, round(speed)) if loop and speed else speed)
        clock = now * bpm / BPM * speed
        duration = seconds * bpm / BPM * speed if loop else None
        w, s, wb, behind, _, sheen, along, _ = field(clock, self.x, self.y, duration)
        vx, vy = vanishing_point(cycles(clock, LOOP, duration) * LOOP)
        norm = np.maximum(np.hypot(self.x - vx, self.y - vy), 1e-6)
        ux, uy = (self.x - vx) / norm, (self.y - vy) / norm
        trail = np.sin(TAU * (along / 410 - cycles(clock, BAR, duration)))
        flow = TAU * (along / 750 + 0.55 * self.relief + 0.08 * (w - wb) * K)
        ridges = TAU * (w * 8 + 1.4 * self.relief + 0.25 * trail)
        wave, cross = np.sin(flow - 2 * phase), np.cos(ridges + phase)
        push = smooth((behind - 0.18) / 0.25)
        drift = TAU * s * 0.7 + phase
        dx = self.dx * (wave + 14 / 12 * push * (0.65 * ux * trail + 0.22 * uy * np.sin(drift)))
        dy = self.dy * (cross + 11 / 9 * push * (0.65 * uy * trail - 0.22 * ux * np.cos(drift)))
        crest = (0.5 + 0.5 * np.cos(ridges + wave - 3 * phase)) ** 4
        heat = smooth((along - 40) / 220) * behind
        gain = 0.84 + 0.16 * wave + 0.55 * crest + 0.16 * heat + 0.12 * (sheen - 1)
        return self.move(tiles, dx, dy, gain, intensity)


class OrganicImageField(Relief):
    """Ondas em torno do centro de contraste, tangentes aos contornos da foto."""

    def __init__(self, tiles):
        super().__init__(tiles)
        rgb = tiles.mean(axis=2) / 255
        contrast = np.hypot(self.gx, self.gy)
        weights = contrast + 0.15 * np.ptp(rgb, axis=2) + 0.01
        x = self.x - np.average(self.x, weights=weights)
        y = self.y - np.average(self.y, weights=weights)
        self.phase = TAU * (np.hypot(x, y) / 630 + self.relief)
        self.tx, self.ty = -self.gy / (0.02 + contrast), self.gx / (0.02 + contrast)

    def sample(self, tiles, progress, intensity=1):
        phase = TAU * progress
        wave = np.sin(self.phase - 2 * phase)
        dx = self.dx * (self.tx * wave + 0.45 * np.cos(self.phase + phase))
        dy = self.dy * (self.ty * wave + 0.6 * np.sin(self.phase - phase))
        return self.move(tiles, dx, dy, 1 + 0.22 * wave, intensity)


class GlyphParticles:
    """Trajetórias vetorizadas; carrega símbolo e cor juntos e retorna à origem."""

    def __init__(self, rows, cols, wind, gravity, turbulence):
        self.y, self.x = np.indices((rows, cols))
        rng = np.random.default_rng(612)
        self.phase = rng.uniform(0, TAU, (rows, cols))
        self.mass = rng.uniform(0.35, 1, (rows, cols))
        self.wind, self.gravity, self.turbulence = wind, gravity, turbulence

    def sample(self, glyphs, color, progress, intensity):
        rows, cols = glyphs.shape
        angle = TAU * progress
        spread = intensity * math.sin(angle / 2) ** 2
        swirl = self.turbulence * np.sin(self.phase + 2 * angle)
        dx = cols * 0.095 * spread * (self.wind * self.mass + swirl)
        dy = (
            rows
            * 0.13
            * spread
            * (self.gravity * self.mass + self.turbulence * np.cos(self.phase + angle))
        )
        x, y = self.x + np.rint(dx).astype(int), self.y + np.rint(dy).astype(int)
        valid = (glyphs != 0) & (x >= 0) & (x < cols) & (y >= 0) & (y < rows)
        out, ink = np.zeros_like(glyphs), np.zeros_like(color)
        # Em colisões, o último glifo na ordem da grade fica em primeiro plano.
        dest = (y[valid], x[valid])
        out[dest], ink[dest] = glyphs[valid], color[valid]
        return out, ink


def video_glyph_atlas(chars, cw, ch, supersample):
    """Gera máscaras tipográficas suaves em resolução ampliada."""
    font_paths = (
        "DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    )
    font_size = max(1, round(min(ch * 0.90, cw / 0.64) * supersample))
    font = load_ttf(font_paths, font_size, load_font)

    masks = []
    for char in chars:
        mask = Image.new("L", (cw * supersample, ch * supersample))
        ImageDraw.Draw(mask).text(
            (cw * supersample / 2, ch * supersample / 2),
            char,
            font=font,
            fill=255,
            anchor="mm",
        )
        masks.append(np.asarray(mask, dtype=np.uint8))
    return np.stack(masks)


STRUCTURAL_RAMP = " .,:;i!+*ox#%"


class StructuralGlyphs:
    """Correspondência de forma 4x4, cobertura real e histerese temporal."""

    def __init__(self, masks, temporal=0.025):
        self.coverage = masks.astype(np.float32).mean(axis=(1, 2)) / 255
        small = np.stack(
            [
                np.asarray(
                    Image.fromarray(m).resize((4, 4), Image.Resampling.BOX), dtype=np.float32
                ).ravel()
                / 255
                for m in masks
            ]
        )
        centered = small - small.mean(axis=1, keepdims=True)
        self.pattern = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-5)
        self.temporal = temporal
        self.previous = self.previous_light = None
        self.exposure = None

    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    coverage_gain, mean_weight, peak_weight, exponent = 0.36, 0.80, 0.20, 0.78
    contrast_gain, threshold, cost_scale = 0.11, 0.035, 2.2

    def _cost(self, normalized, target, weight):
        similarity = np.einsum("rci,gi->rcg", normalized, self.pattern, optimize=False)
        return (
            self.cost_scale * (target[..., None] - self.coverage) ** 2
            - weight[..., None] * similarity
        )

    def _history(self, light, mean):
        tolerance = None
        if self.previous_light is not None and self.temporal > 0:
            stable = np.abs(mean - self.previous_light) < 0.075
            tolerance = np.where(stable, np.float32(self.temporal), np.float32(-1))
        self.previous_light = mean
        return tolerance

    def select(self, tiles):
        light = (tiles.astype(np.float32) @ self.luma) / 255
        mean, peak = light.mean(axis=2), light.max(axis=2)
        tone = self.mean_weight * mean + self.peak_weight * peak
        target = self.coverage_gain * np.clip(tone**self.exponent, 0, 1)
        centered = light - mean[..., None]
        normalized = centered / np.maximum(np.linalg.norm(centered, axis=2, keepdims=True), 1e-5)
        weight = self.contrast_gain * smooth((light.std(axis=2) - self.threshold) / 0.15)
        chosen = np.empty(mean.shape, dtype=np.int32)
        tolerance = self._history(light, mean)
        for start in range(0, mean.shape[0], 24):
            sl = slice(start, start + 24)
            cost = self._cost(normalized[sl], target[sl], weight[sl])
            best = cost.argmin(axis=2)
            if tolerance is not None:
                old = self.previous[sl]
                old_cost = np.take_along_axis(cost, old[..., None], axis=2)[..., 0]
                best_cost = np.take_along_axis(cost, best[..., None], axis=2)[..., 0]
                best = np.where(old_cost <= best_cost + tolerance[sl], old, best)
            chosen[sl] = best
        chosen[peak < 0.025] = 0
        self.previous = chosen.copy()
        return chosen

    def grade(self, tiles, gamma):
        # Ajuste cromático pela luminância, sem alterar a escolha do glifo.
        rgb = tiles.astype(np.float32).mean(axis=2) / 255
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        bright = float(np.percentile(lum, 95))
        exposure = float(np.clip(0.78 / max(bright, 0.20), 0.85, 1.7))
        self.exposure = (
            exposure if self.exposure is None else 0.90 * self.exposure + 0.10 * exposure
        )
        local = blur_cells(lum, 2)
        target = np.clip((lum**gamma) * self.exposure + 0.32 * (lum - local), 0, 1)
        gain = np.minimum(target / np.maximum(lum, 0.001), 1 / np.maximum(rgb.max(axis=2), 0.001))
        return np.rint(np.clip(rgb * gain[..., None], 0, 1) * 255).astype(np.uint8)


V5_RAMP = " .,:;!iIl+*oxXvV<>^~_-=()[]{}rntfJ7LYkO0Q8B%#@&$"


class AdaptiveGlyphs(StructuralGlyphs):
    """Motor 5.0: estabilidade sensível a movimento e cortes, cor local."""

    def __init__(self, masks, temporal=0.025, fps=30):
        super().__init__(masks, temporal)
        self.cut = False
        self.alpha = 1 - math.exp(-1 / (max(fps, 1) * 0.32))

    coverage_gain, mean_weight, peak_weight, exponent = 0.43, 0.78, 0.22, 0.85
    contrast_gain, threshold, cost_scale = 0.15, 0.025, 2.5

    def _history(self, light, mean):
        self.cut = False
        tolerance = None
        if self.previous_light is not None:
            motion = np.abs(light - self.previous_light).mean(axis=2)
            self.cut = float(np.mean(motion > 0.13)) > 0.48
            if not self.cut and self.temporal > 0:
                tolerance = self.temporal * (1 - smooth((motion - 0.012) / 0.12))
        self.previous_light = light
        return tolerance

    def grade(self, tiles, gamma):
        rgb = tiles.astype(np.float32) / 255
        light = rgb @ self.luma
        mean = light.mean(axis=2)
        # Cor ponderada pelas amostras iluminadas.
        weights = 0.12 + light**1.5
        ink = (rgb * weights[..., None]).sum(axis=2) / weights.sum(axis=2)[..., None]
        lum = ink @ self.luma
        bright = float(np.percentile(mean, 95))
        exposure = float(np.clip(0.74 / max(bright, 0.18), 0.80, 1.85))
        self.exposure = (
            exposure
            if self.exposure is None or self.cut
            else (1 - self.alpha) * self.exposure + self.alpha * exposure
        )
        local = blur_cells(mean, 2)
        target = np.clip(lum**gamma * self.exposure + 0.48 * (mean - local), 0, 1)
        gain = np.minimum(target / np.maximum(lum, 0.001), 1 / np.maximum(ink.max(axis=2), 0.001))
        return np.rint(np.clip(ink * gain[..., None], 0, 1) * 255).astype(np.uint8)


def selective_bloom(art, emission, gain):
    if gain <= 0:
        return art
    # Somente a emissão dos glifos: fundo, disco e painel não recebem bloom.
    lut = [round(255 * max(0, (i / 255 - 0.45) / 0.55) * gain) for i in range(256)]
    glow = (
        emission.point(lut * 3)
        .resize((max(1, art.width // 3), max(1, art.height // 3)), Image.Resampling.BOX)
        .filter(ImageFilter.GaussianBlur(1.1))
    )
    return ImageChops.add(art, glow.resize(art.size, Image.Resampling.BILINEAR))


def compose_video_glyphs(
    glyphs,
    masks,
    color,
    bg,
    rows,
    cols,
    cw,
    ch,
    supersample,
    clip_w,
    clip_h,
    bloom=0.0,
    photo=None,
    opacity=0.0,
    alpha_scale=None,
):
    """Compõe os caracteres e, no modo híbrido, mistura a fotografia ao fundo."""
    rw, rh = cols * cw * supersample, rows * ch * supersample
    selected = masks[glyphs]
    if alpha_scale is not None:
        # Cintilação: a opacidade do glifo cai célula a célula até sumir no fundo.
        selected = np.rint(selected.astype(np.float32) * alpha_scale[..., None, None]).astype(
            np.uint8
        )
    alpha = Image.fromarray(selected.transpose(0, 2, 1, 3).reshape(rh, rw))
    ink = Image.fromarray(color).resize((rw, rh), Image.Resampling.NEAREST)
    base = Image.new("RGB", (rw, rh), tuple(int(value) for value in bg))
    if photo is not None and opacity > 0:
        base = Image.blend(base, photo.resize((rw, rh), Image.Resampling.BILINEAR), opacity)
    crop = (0, 0, clip_w * supersample, clip_h * supersample)
    art = (
        Image.composite(ink, base, alpha)
        .crop(crop)
        .resize((clip_w, clip_h), Image.Resampling.LANCZOS)
    )
    if bloom > 0:
        emission = Image.composite(ink, Image.new("RGB", (rw, rh)), alpha).crop(crop)
        emission = emission.resize((clip_w, clip_h), Image.Resampling.LANCZOS)
        art = selective_bloom(art, emission, bloom)
    return art


@lru_cache(maxsize=1)
def _blood_tear_sprite(size):
    """Carrega a lágrima recortada da referência de entrada."""
    path = pathlib.Path(__file__).resolve().parent / "assets" / "lagrima_sangue.png"
    if not path.exists():
        return None
    with Image.open(path) as image:
        original_height = image.height
        sprite = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    alpha = np.asarray(sprite)[..., 3].astype(np.float32) / 255.0
    ys, xs = np.where(alpha > 0.12)
    if not len(xs):
        return None
    x0, y0 = int(xs.min()), int(ys.min())
    sprite = sprite.crop((x0, y0, int(xs.max()) + 1, int(ys.max()) + 1))
    alpha = np.asarray(sprite)[..., 3].astype(np.float32) / 255.0
    cols = np.arange(sprite.width, dtype=np.float32)
    count = np.maximum(alpha.sum(axis=1), 1e-6)
    row_cx = (alpha * cols).sum(axis=1) / count
    drop_h = min(max(4, round(68 * size[1] / original_height)), sprite.height)
    drop_top = sprite.height - drop_h
    weight = count[drop_top:]
    drop_cy = float((np.arange(drop_h) * weight).sum() / max(float(weight.sum()), 1e-6))
    drop = sprite.crop((0, drop_top, sprite.width, sprite.height))
    return sprite, row_cx, drop, drop_top, drop_cy, x0, y0


def has_reference_tear(source):
    """Reconhece também cópias renomeadas pela cor na máscara da lágrima."""
    path = pathlib.Path(__file__).resolve().parent / "assets" / "lagrima_sangue.png"
    if not path.exists():
        return False
    with Image.open(path) as sprite, Image.open(source) as image:
        if abs(image.width / image.height - sprite.width / sprite.height) > 0.005:
            return False
        ref = np.asarray(sprite.convert("RGBA").resize((448, 560)), dtype=np.int16)
        mask = ref[..., 3] > 220
        if not mask.any():
            return False
        actual = np.asarray(image.convert("RGB").resize((448, 560)), dtype=np.int16)
        return np.mean(np.abs(actual[mask] - ref[mask, :3])) < 15


def prepare_tear_plate(reference, destination):
    """Repõe a pele sob a lágrima já fotografada, usando as bordas de cada linha."""
    with Image.open(reference) as source:
        plate = np.array(source.convert("RGB"))
    with Image.open(
        pathlib.Path(__file__).resolve().parent / "assets" / "lagrima_sangue.png"
    ) as sprite:
        mask = np.asarray(
            sprite.getchannel("A")
            .resize((plate.shape[1], plate.shape[0]))
            .filter(ImageFilter.MaxFilter(17))
        )
    for y in np.flatnonzero(mask.max(axis=1)):
        xs = np.flatnonzero(mask[y])
        left, right = max(0, xs[0] - 1), min(plate.shape[1] - 1, xs[-1] + 1)
        weight = np.linspace(0, 1, right - left + 1)[:, None]
        plate[y, left : right + 1] = plate[y, left] * (1 - weight) + plate[y, right] * weight
    Image.fromarray(plate).save(destination)


def draw_blood_tear(art, progress):
    """Revela o filete da referência descendo e leva a gota na ponta."""
    progress %= 1.0
    opacity = smooth(progress / 0.12) * smooth((1 - progress) / 0.19)
    if opacity <= 0:
        return
    data = _blood_tear_sprite(art.size)
    if data is None:
        _draw_blood_tear_procedural(art, progress)
        return
    sprite, row_cx, drop, drop_top, drop_cy, x0, y0 = data
    growth = smooth(min(1.0, progress / 0.14))
    travel = smooth((progress - 0.10) / 0.54)
    head = drop_cy + drop_top * travel
    scale = 0.32 + 0.68 * growth
    py = round(head - drop_cy * scale)
    cut = max(1, min(sprite.height, py + 2))
    region = art.crop((x0, y0, x0 + sprite.width, y0 + sprite.height))
    layer = region.copy()
    trail = sprite.crop((0, 0, sprite.width, cut))
    layer.paste(trail, (0, 0), trail)
    size = (max(2, round(drop.width * scale)), max(2, round(drop.height * scale)))
    drop = drop.resize(size, Image.Resampling.LANCZOS)
    shift = row_cx[min(max(py, 0), len(row_cx) - 1)] - row_cx[drop_top] * scale
    if travel >= 1:
        layer = region.copy()
        layer.paste(sprite, (0, 0), sprite)
    else:
        layer.paste(drop, (round(shift), py), drop)
    art.paste(Image.blend(region, layer, float(opacity)), (x0, y0))


def _bilinear_sample(img, sx, sy):
    """Amostra bilinear de uma imagem (h, w, canais)."""
    h, w = img.shape[:2]
    sx = np.clip(sx, 0, w - 1)
    sy = np.clip(sy, 0, h - 1)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


@lru_cache(maxsize=1)
def _live_tear_sprite():
    """Sprite fotográfico da lágrima, com alfa suave."""
    path = pathlib.Path(__file__).resolve().parent / "assets" / "lagrima_viva.png"
    if not path.exists():
        return None
    sprite = Image.open(path).convert("RGBA")
    return sprite if sprite.getbbox() else None


@lru_cache(maxsize=2)
def _live_tear_scaled(size):
    """Sprite da lágrima já no tamanho do quadro (o redimensionamento é caro)."""
    sprite = _live_tear_sprite()
    if sprite is None or sprite.size == size:
        return sprite
    return sprite.resize(size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=2)
def _tear_geometry(size):
    sprite = _live_tear_scaled(size)
    if sprite is None:
        return None
    box = sprite.getchannel("A").point(lambda a: 255 if a > 5 else 0).getbbox()
    if box is None:
        return None
    rgba = np.asarray(sprite.crop(box), dtype=np.float32)
    alpha = rgba[..., 3:4] / 255
    h, w = alpha.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return box, rgba[..., :3] * alpha, alpha, xx, yy, (xx + 0.5) / w, (yy + 0.5) / h


def animate_blood_tear(art, progress):
    """Ondula só a lágrima, com brilho molhado descendo pelo filete.

    O retrato e o painel ficam parados. A lágrima recortada da referência
    é deformada por um campo de ondas e recebe uma faixa especular que
    percorre o sangue, então o único movimento do vídeo é o dela.
    """
    geometry = _tear_geometry(art.size)
    if geometry is None:
        return
    box, premultiplied, a, xx, yy, u, v = geometry
    region = np.asarray(art.crop(box), dtype=np.float32)
    progress %= 1
    # A fase desce: a ondulação acompanha o escorrer do líquido.
    wave = np.sin(TAU * (3.6 * v - 4.0 * progress) + 0.7 * np.sin(TAU * u))
    dy = (2.2 + 3.0 * v) * wave
    dy += 2.6 * smooth((v - 0.82) / 0.18) * math.sin(TAU * (3.0 * progress + 0.2))
    dx = 2.2 * np.sin(TAU * (2.1 * v - 2.0 * progress) + 1.3) * (0.35 + 0.65 * v)

    src_x = xx - dx
    src_y = yy - dy
    warped = _bilinear_sample(premultiplied, src_x, src_y)
    warped_a = _bilinear_sample(a, src_x, src_y)

    # Faixa de luz na superfície molhada, descendo quatro vezes no vídeo.
    band = -0.20 + 1.40 * ((progress * 4.0) % 1.0)
    glint = np.exp(-0.5 * ((v - band) / 0.05) ** 2)[..., None]
    sheen = np.array([255.0, 232.0, 220.0], dtype=np.float32)[None, None, :]
    warped += (sheen * warped_a - warped) * (0.38 * glint)

    # A gota respira e acumula brilho no fundo.
    pulse = 0.5 + 0.5 * np.sin(TAU * (3.0 * progress - 0.15))
    bead = smooth((v - 0.80) / 0.20)[..., None]
    warped += (sheen * warped_a - warped) * (0.18 * bead * pulse)

    out = region * (1 - warped_a) + warped
    art.paste(Image.fromarray(np.rint(np.clip(out, 0, 255)).astype(np.uint8)), box)


MATRIX_CHARS = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝ0123456789@#$%&*+-<>[]{}/\\|"

MATRIX_FONT_FILES = [
    "C:/Windows/Fonts/msgothic.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/vlgothic/VL-Gothic-Regular.ttf",
]


def load_matrix_font(size):
    """Fonte com katakana de meia largura para a chuva digital."""
    return load_ttf(MATRIX_FONT_FILES, size, load_font)


def make_matrix_rain(width, height, cell_w=17, cell_h=23):
    """Estado fixo das colunas de chuva digital."""
    cols = max(1, width // cell_w)
    rng = np.random.default_rng(427)
    xs = (np.arange(cols) * cell_w + cell_w // 2).astype(int)
    speed = rng.uniform(150, 520, cols)
    phase = rng.uniform(0, height + 520, cols)
    length = rng.integers(11, 30, cols)
    strength = rng.uniform(0.65, 1.0, cols)
    chars = [
        [MATRIX_CHARS[int(v)] for v in rng.integers(0, len(MATRIX_CHARS), 30)] for _ in range(cols)
    ]
    return xs, speed, phase, length, strength, chars, cell_h


def matrix_frame(img, t, font, rain, bottom=None, seconds=19):
    """Desenha a chuva de glifos sobre o retrato, sem tocar no painel.

    A imagem mantém as cores originais: o efeito Matrix é só a chuva verde
    com um leve halo, limitada à área do retrato (acima do painel).
    """
    width, height = img.size
    limit = height if bottom is None else max(0, min(bottom, height))
    if not limit:
        return img
    layer = Image.new("RGBA", (width, limit))
    t %= seconds
    xs, speed, phase, length, strength, chars, cell_h = rain
    span = limit + 31 * cell_h
    tick = int(t * 10 / loop_period(seconds, 10 / 9))
    for c in range(len(xs)):
        head = (phase[c] + span * t / loop_period(seconds, span / speed[c])) % span - cell_h
        pool = chars[c]
        a_col = strength[c]
        for i in range(length[c]):
            y = head - i * cell_h
            if y < -cell_h or y > limit:
                continue
            ch = pool[(tick * 3 + i + c * 5) % len(pool)]
            if i == 0:
                color = (218, 255, 228, int(255 * a_col))
            elif i < 2:
                color = (86, 255, 142, int(235 * a_col))
            else:
                fade = max(0.0, 1.0 - i / length[c])
                color = (
                    0,
                    int(175 + 70 * fade),
                    int(52 + 68 * fade),
                    int(215 * fade**1.2 * a_col),
                )
            mask, left, top = glyph_mask(font, ch)
            layer.paste(color, (int(xs[c]) + left, int(y) + top), mask)

    glow = layer.filter(ImageFilter.GaussianBlur(2.2))
    effect = Image.alpha_composite(glow, layer)
    result = img.copy()
    result.paste(effect, (0, 0), effect)
    return result


def _draw_blood_tear_procedural(art, progress):
    """Versão de reserva: filete desenhado quando o sprite não existe.

    Segue a referência: filete largo, com lombadas e borda irregular,
    brilho molhado e uma gota pendurada na ponta. O miolo é opaco e as
    bordas deixam o glifo aparecer, para não parecer um tubo.
    """
    w, h = art.size
    start_x, start_y = TEAR_ORIGIN[0] * w, TEAR_ORIGIN[1] * h
    length = 0.300 * h
    if progress <= 0:
        return
    growth = smooth(min(1.0, progress / 0.14))
    travel = smooth((progress - 0.16) / 0.76)
    head = length * travel

    # O filete desce pela bochecha e abre de leve para a direita.
    def center(distance):
        u = np.clip(distance / length, 0.0, 1.0)
        return start_x + w * (
            0.125 * u**1.5
            + 0.009 * np.sin(2.6 * math.pi * u + 0.4)
            + 0.004 * np.sin(6.4 * math.pi * u + 1.9)
        )

    pad = int(0.045 * w)
    box = (
        max(0, int(start_x - 0.05 * w)),
        max(0, int(start_y - pad)),
        min(w, int(start_x + 0.20 * w)),
        min(h, math.ceil(start_y + head + pad)),
    )
    yy, xx = np.ogrid[box[1] : box[3], box[0] : box[2]]
    y = yy - start_y
    u = np.clip(y / max(1.0, length), 0.0, 1.0)

    dx = xx - center(y)
    # Largo no canto do olho, afina no meio e engrossa junto da gota.
    width = w * (
        0.0026
        + 0.0030 * np.exp(-np.maximum(y, 0) / (0.16 * h))
        + 0.0024 * np.exp(-np.maximum(head - y, 0) / (0.10 * h))
    )
    # Lombadas do líquido: o filete não tem largura constante.
    width = width * (
        1.0 + 0.26 * np.sin(y / (0.018 * h) + 0.9) + 0.12 * np.sin(y / (0.0055 * h) + 2.4)
    )
    # Borda irregular (ruído em pixels) para não parecer um tubo liso.
    rough = 0.75 * np.sin(xx * 0.55 + yy * 0.35) + 0.45 * np.sin(xx * 0.21 - yy * 0.63 + 1.7)
    film = smooth((width - np.abs(dx + rough) + 0.7) / 1.4) * ((y >= 0) & (y <= head))
    film = film * (0.74 + 0.24 * u)

    # Gota pendurada: elipsoide alongado, com a ponta puxada para cima.
    rx = max(0.6, 0.0068 * w * growth)
    ry = max(0.7, 0.0108 * w * growth * (1.0 + 0.22 * travel))
    bx = (xx - center(head)) / rx
    by = (y - head) / ry
    dist = np.hypot(bx, by) * (1.0 + 0.34 * np.clip(-by, 0, 1))
    bead = smooth((1 - dist) * max(1.0, rx * 1.5))

    alpha = np.maximum(film * 0.90, bead * 0.96)
    if not np.any(alpha):
        return

    skin = np.asarray(art.crop(box), dtype=np.float32)
    out = skin + (np.array([88, 3, 12]) - skin) * alpha[..., None]
    # Miolo mais vivo, com veios que acompanham a descida.
    vein = 0.5 + 0.5 * np.sin(y / (0.010 * h) + 2.0 * dx / np.maximum(width, 0.1))
    core = np.exp(-((dx / (0.55 * width)) ** 2)) * film
    out += (np.array([148, 12, 24]) - out) * (core * (0.30 + 0.26 * vein))[..., None]
    # Brilho molhado estreito e sombra úmida na outra borda.
    sheen = np.exp(-(((dx + 0.28 * width) / (0.17 * width)) ** 2)) * film
    out += (np.array([248, 176, 166]) - out) * (sheen * 0.62)[..., None]
    shade = np.exp(-(((dx - 0.58 * width) / (0.30 * width)) ** 2)) * film
    out += (np.array([40, 0, 5]) - out) * (shade * 0.45)[..., None]
    # Volume da gota: núcleo, borda escura e reflexo especular.
    out += (np.array([154, 14, 26]) - out) * (bead * 0.40)[..., None]
    rim = smooth((dist - 0.58) / 0.36) * bead
    out += (np.array([42, 0, 5]) - out) * (rim * 0.55)[..., None]
    spec = np.exp(-(((bx + 0.30) / 0.30) ** 2 + ((by + 0.40) / 0.26) ** 2)) * bead
    out += (np.array([255, 214, 206]) - out) * (spec * 0.72)[..., None]
    art.paste(Image.fromarray(out.clip(0, 255).astype(np.uint8)), box[:2])


@dataclass(frozen=True, kw_only=True)
class ClipOptions:
    width: int = 1080
    fps: int = 30
    seconds: float = 19.0
    monochrome: bool = False
    light_wave: bool = False
    star_rain: bool = False
    diamond_pave: bool = False
    orbital: bool = False
    folds: bool = False
    reflection: bool = False
    circular_reflection: bool = False
    vhs: bool = False
    pulse: bool = False
    crt: bool = False
    decode: bool = False
    depth: bool = False
    emerge: bool = False
    volumetrica: bool = False
    structural: bool = False
    gamma: float = 0.78
    temporal: float = 0.025
    bloom: float = 0.25
    background_opacity: float = 0.0
    supersample: int = 2
    adaptive: bool = False
    cell_width: int = VIDEO_CELL_W
    cell_height: int = VIDEO_CELL_H
    no_panel: bool = False
    black_background: bool = False
    twinkle: bool = False
    ember_eye: bool = False
    blood_tear: bool = False
    live_tear: bool = False
    matrix: bool = False
    generator: bool = False
    eye_echo: bool = False
    heart_3d: bool = False
    rotations: int = 1
    levitation: float = 0.5
    heartbeat: bool = True
    fire: bool = True
    sparks: bool = True
    dynamic_generator: bool = False
    organic_generator: bool = False
    intensity_scale: float = 1.0
    speed: float = 1.0
    bpm: float = BPM
    perfect_loop: bool = False
    particles: bool = False
    wind: float = 0.0
    gravity: float = 0.0
    turbulence: float = 1.0


@dataclass(frozen=True)
class StreamInfo:
    width: int
    height: int
    aspect: float
    still_image: bool


def probe_source(source):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
            str(source),
        ]
    )
    streams = json.loads(probe)["streams"]
    if not streams:
        raise ValueError("O arquivo não contém uma faixa de vídeo.")
    stream = streams[0]
    aspect = stream["width"] / stream["height"]
    sar = stream.get("sample_aspect_ratio", "1:1")
    if sar not in ("N/A", "0:1"):
        aspect *= Fraction(sar.replace(":", "/"))
    for side in stream.get("side_data_list", []):
        if abs(side.get("rotation", 0)) % 180 == 90:
            aspect = 1 / aspect
    still = source.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return StreamInfo(stream["width"], stream["height"], aspect, still)


class ClipRenderer:
    """Estado de um clipe. Cada instância possui a própria grade, painel e histórico."""

    def __init__(self, opts: ClipOptions, probe: StreamInfo):
        self.opts = opts
        self.still_image = probe.still_image
        self.frame_seconds = 1 / opts.fps
        self.total_frames = max(1, math.floor(opts.seconds * opts.fps + 0.5))
        self.first_frame = None
        aspect = probe.aspect
        self.height = max(2, 2 * round(opts.width * 16 / 9 / 2))
        if sum((opts.generator, opts.dynamic_generator, opts.organic_generator)) > 1:
            raise ValueError("Escolha apenas um gerador.")
        local_fire = opts.heart_3d and opts.dynamic_generator
        self.field_type = (
            DynamicImageField
            if opts.dynamic_generator and not local_fire
            else OrganicImageField
            if opts.organic_generator
            else ImageField
            if opts.generator
            else None
        )
        self.structural = (
            opts.structural
            or opts.adaptive
            or self.field_type is not None
            or opts.particles
            or opts.heart_3d
        )
        self.panel_y = self.height if opts.no_panel else self.height - panel_height(self.height)
        max_clip_h = max(1, self.panel_y)
        self.clip_w = max(1, min(opts.width, round(max_clip_h * aspect)))
        self.clip_h = max(1, min(max_clip_h, round(self.clip_w / aspect)))
        self.clip_xy = ((opts.width - self.clip_w) // 2, (self.panel_y - self.clip_h) // 2)
        self.stars = np.random.default_rng(42).random((36, 3)) if opts.star_rain else None
        self.panel_scale = (self.height - self.panel_y) / PANEL_H
        self.fonts = {"code": load_font(max(6, P(19 * self.panel_scale)))}
        self.matrix_font = (
            load_matrix_font(max(10, round(18 * opts.width / 1080))) if opts.matrix else None
        )
        self.rain = make_matrix_rain(opts.width, self.height) if opts.matrix else None
        self.src = pathlib.Path(__file__).read_text(encoding="utf-8").splitlines()
        background = (0, 0, 0) if opts.black_background else COVER_BG
        self.canvas = Image.new("RGB", (opts.width, self.height), background)
        self.last_highlight = None
        # Apenas efeitos que alteram as amostras, a luz ou os glifos invalidam a base.
        self.cache_base = self.still_image and not any(
            (
                opts.monochrome,
                opts.light_wave,
                opts.orbital,
                opts.depth,
                opts.emerge,
                opts.crt,
                opts.reflection,
                opts.circular_reflection,
                opts.ember_eye,
                opts.decode,
                opts.twinkle,
                self.field_type,
                opts.particles,
            )
        )
        self.cached_art = None
        # Células maiores reduzem a densidade e dão espaço para cada glifo respirar.
        self.cols = max(1, math.ceil(self.clip_w / opts.cell_width))
        self.rows = max(1, math.ceil(self.clip_h / opts.cell_height))
        self.swarm = (
            GlyphParticles(self.rows, self.cols, opts.wind, opts.gravity, opts.turbulence)
            if opts.particles
            else None
        )
        if opts.ember_eye:
            # Centro da pupila neste retrato; os raios são relativos à largura da arte.
            eye_x = (np.arange(self.cols) + 0.5) / self.cols - 0.47
            eye_y = (((np.arange(self.rows) + 0.5) / self.rows - 0.44) * self.clip_h / self.clip_w)[
                :, None
            ]
            self.eye_angle = np.arctan2(eye_y, eye_x)
            eye_radius = np.hypot(eye_x, eye_y)
            self.iris = np.exp(-0.5 * ((eye_radius - 0.067) / 0.030) ** 2)
        self.reflection = opts.reflection or opts.circular_reflection
        if self.reflection:
            nx = (np.arange(self.cols) + 0.5) / self.cols
            ny = ((np.arange(self.rows) + 0.5) / self.rows)[:, None]
            self.reflection_axis = nx + 0.23 * ny
            if opts.circular_reflection:
                self.reflection_axis = (
                    1.23
                    * np.hypot((nx - 0.5) * self.clip_w, (ny - 0.5) * self.clip_h)
                    / (0.5 * math.hypot(self.clip_w, self.clip_h))
                )
            self.flecks = np.random.default_rng(9).random((self.rows, self.cols)) > 0.95
        if opts.orbital:
            x = (np.linspace(0, 1, self.cols) - 0.54) * self.clip_w / min(self.clip_w, self.clip_h)
            y = (
                (np.linspace(0, 1, self.rows)[:, None] - 0.64)
                * self.clip_h
                / min(self.clip_w, self.clip_h)
            )
            self.orbit_radius = np.hypot(x, y)
            self.orbit_angle = np.arctan2(y, x)
        self.light_wave = opts.light_wave or opts.monochrome or opts.orbital
        if self.light_wave:
            # Usar pixels da imagem final mantém o pulso circular mesmo em clipes largos.
            x = ((np.arange(self.cols) + 0.5) / self.cols - 0.5) * self.clip_w
            y = ((np.arange(self.rows) + 0.5) / self.rows - 0.5) * self.clip_h
            self.radial = np.hypot(x, y[:, None]) / (0.5 * math.hypot(self.clip_w, self.clip_h))
        self.cw, self.ch = opts.cell_width, opts.cell_height
        self.ramp = V5_RAMP if opts.adaptive else (STRUCTURAL_RAMP if self.structural else RAMP)
        self.strokes = "|-\\/"
        self.bg_flat = np.array(background, dtype=np.uint16)
        self.twinkle_phase = self.twinkle_cycles = None
        if opts.twinkle:
            # Cada célula some e volta no próprio ritmo, com fase sorteada; o número
            # de ciclos é inteiro na duração para o loop fechar sem salto.
            rng = np.random.default_rng(1209)
            self.twinkle_phase = rng.random((self.rows, self.cols))
            self.twinkle_cycles = np.maximum(
                1, np.rint(opts.seconds / rng.uniform(2.6, 4.8, (self.rows, self.cols)))
            ).astype(int)
        if opts.crt:
            # Rastro de fósforo + scanlines + vinheta, calculados uma vez por vídeo.
            self.trail = np.zeros((self.rows, self.cols), dtype=float)
            self.scan = 1.0 - 0.22 * (np.arange(self.rows)[:, None] % 2)
            yy, xx = np.mgrid[0 : self.rows, 0 : self.cols]
            self.vignette = 1.0 - 0.35 * (
                ((xx / self.cols - 0.5) ** 2 + (yy / self.rows - 0.5) ** 2) / 0.5
            )
        self.masks = video_glyph_atlas(self.ramp + self.strokes, self.cw, self.ch, opts.supersample)
        ramp_count = len(self.ramp)
        ramp_order = sorted(range(ramp_count), key=lambda index: self.masks[index].sum())
        self.ramp = "".join(self.ramp[index] for index in ramp_order)
        self.masks = np.concatenate((self.masks[ramp_order], self.masks[ramp_count:]), axis=0)
        self.engine = (
            AdaptiveGlyphs(self.masks, opts.temporal, opts.fps)
            if opts.adaptive
            else StructuralGlyphs(self.masks, opts.temporal)
            if self.structural
            else None
        )
        self.sample_side = 4 if self.structural else 2
        # Com híbrido, recebe fotografia na resolução da arte; sem híbrido, só a grade.
        self.photo_enabled = self.structural and opts.background_opacity > 0
        self.grid_w, self.grid_h = self.cols * self.sample_side, self.rows * self.sample_side
        self.decode_w, self.decode_h = (
            (self.cols * self.cw, self.rows * self.ch)
            if self.photo_enabled
            else (self.grid_w, self.grid_h)
        )
        # Mapeia sombras, meios-tons e luzes do clipe para as tintas da capa.
        inks = np.array([COVER_BG, PURPLE * 255, LILAC * 255, RED * 255, PINK * 255, GOLD * 255])
        levels = [0, 32, 100, 160, 205, 255]
        self.palette = np.rint(
            np.column_stack([np.interp(np.arange(256), levels, channel) for channel in inks.T])
        ).astype(np.uint8)
        self.echo = (
            EyeEcho(self.clip_w, self.clip_h, self.cols, self.rows) if opts.eye_echo else None
        )
        self.heart = None
        if opts.heart_3d:
            if not self.still_image or abs(aspect - 1790 / 2240) > 0.005 or self.clip_w < 32:
                raise ValueError(
                    "--coracao-3d requer a foto vertical da mão com o coração (1790×2240)."
                )
            if (probe.width, probe.height) not in ((1790, 2240), (HEART_REF_W, HEART_REF_H)):
                print(
                    "aviso: --coracao-3d é calibrado para a foto de referência; "
                    "outra imagem pode deixar o fundo estranho.",
                    file=sys.stderr,
                )
            clock = opts.seconds * opts.speed * opts.bpm / BPM if local_fire else None
            self.heart = Heart3D(
                self.clip_w,
                opts.seconds,
                opts.rotations,
                opts.levitation,
                opts.heartbeat,
                opts.fire,
                opts.sparks,
                clock,
                opts.intensity_scale,
                self.cw,
                self.ch,
                background,
            )
        self.post_effects = any(
            (
                opts.pulse,
                opts.blood_tear,
                opts.live_tear,
                opts.folds,
                opts.orbital,
                opts.diamond_pave,
                opts.star_rain,
                opts.vhs,
                self.echo,
                self.heart,
            )
        )
        self.size = self.decode_w * self.decode_h * 3
        self.reflection_period = loop_period(opts.seconds, 18 * BEAT)
        self.wave_period = loop_period(opts.seconds, 2 * BAR)

    def prepare_input(self, data):
        if len(data) != self.size:
            raise ValueError("Quadro incompleto na entrada.")
        raw = np.frombuffer(data, np.uint8).reshape(self.decode_h, self.decode_w, 3)
        photo = Image.fromarray(raw) if self.photo_enabled else None
        grid = (
            np.asarray(photo.resize((self.grid_w, self.grid_h), Image.Resampling.BOX))
            if self.photo_enabled
            else raw
        )
        samples = grid.reshape(self.rows, self.sample_side, self.cols, self.sample_side, 3)
        tiles = samples.transpose(0, 2, 1, 3, 4).reshape(
            self.rows, self.cols, self.sample_side**2, 3
        )
        return photo, tiles, self.field_type(tiles) if self.field_type else None

    def transform_input(self, prepared, now):
        photo, tiles, image_field = prepared
        height = None
        progress = now * self.opts.speed / self.opts.seconds
        if self.field_type is DynamicImageField:
            tiles = image_field.sample(
                tiles,
                now,
                self.opts.seconds,
                self.opts.intensity_scale,
                self.opts.bpm,
                self.opts.perfect_loop,
                self.opts.speed,
            )
        elif image_field:
            tiles = image_field.sample(tiles, progress, self.opts.intensity_scale)
        if self.opts.orbital:
            progress = now / self.opts.seconds
            envelope = math.sin(math.pi * progress) ** 2
            wave = np.sin(TAU * (self.orbit_radius * 4 - progress * 5))
            displacement = 0.018 * self.cols * envelope * wave * np.exp(-self.orbit_radius)
            displacement *= smooth((self.orbit_radius - 0.12) / 0.08)
            ix = np.arange(self.cols) - displacement * np.sin(self.orbit_angle)
            ix = np.clip(ix, 0, self.cols - 1)
            left = ix.astype(int)
            weight = (ix - left)[..., None, None]
            iy = np.arange(self.rows)[:, None]
            tiles = (
                tiles[iy, left] * (1 - weight)
                + tiles[iy, np.minimum(left + 1, self.cols - 1)] * weight
            )
        if self.opts.depth or self.opts.emerge or self.opts.volumetrica:
            # A altura sai do quadro ainda sem paralaxe, senão ela se realimenta.
            height = depth_field(tiles.mean(axis=2))
        if self.opts.depth:
            # Dolly lento: o que está perto cresce mais que o fundo,
            # e um resto de balanço lateral separa as camadas.
            # O ciclo fecha na duração do clipe, então o loop não pula.
            sway = math.sin(TAU * now / self.opts.seconds)
            dolly = 0.045 * sway * height
            swell = 1.1 * (height - height.mean()) * sway
            tiles = warp_cells(
                tiles,
                dolly * (np.arange(self.cols)[None, :] - 0.5 * self.cols) + swell,
                dolly * (np.arange(self.rows)[:, None] - 0.5 * self.rows) + 0.55 * swell,
            )
        if self.opts.emerge:
            # O sujeito nasce da cor chapada do fundo, e o que está
            # perto chega antes do que está longe. No fim o caminho
            # se desfaz, então o loop continua fechando.
            emerge_ramp = min(1.5, self.opts.seconds / 4)
            glow = min(
                smooth(now / emerge_ramp),
                smooth((self.opts.seconds - now) / emerge_ramp),
            )
            lag = 0.55 * (1 - height)
            reveal = smooth((glow - lag) / np.maximum(1 - lag, 1e-3))
            back = background_tone(tiles.mean(axis=2))
            tiles = tiles * reveal[..., None, None] + back[None, None, :] * (
                1 - reveal[..., None, None]
            )
        if self.photo_enabled and (
            self.field_type or self.opts.orbital or self.opts.depth or self.opts.emerge
        ):
            transformed = tiles.reshape(self.rows, self.cols, 4, 4, 3).transpose(0, 2, 1, 3, 4)
            photo = Image.fromarray(
                np.rint(np.clip(transformed, 0, 255))
                .astype(np.uint8)
                .reshape(self.grid_h, self.grid_w, 3)
            )
        return photo, tiles, height

    def shade(self, tiles, height, structural_color, now, count):
        light = tiles @ np.array([0.2126, 0.7152, 0.0722])
        peak = light.max(axis=2)
        intensity = np.sqrt(peak / 255)
        base_intensity = intensity.copy() if self.structural else None
        if self.opts.crt:
            if self.still_image and count == 0:
                self.trail = intensity.copy()
            self.trail = np.maximum(intensity, self.trail * 0.84)
            intensity = self.trail * self.scan * self.vignette
        if self.light_wave:
            # O anel nasce no centro, se expande e se apaga sem corte.
            phase = (now / self.wave_period) % 1.0
            envelope = smooth(phase / 0.10) * (1 - smooth(phase))
            shine = envelope * np.exp(-0.5 * ((self.radial - phase) / 0.09) ** 2)
            base_gain = 0.85 if self.opts.monochrome else 1.42
            gain = base_gain + 0.5 * shine
            intensity = np.minimum(1, intensity * gain)
        if self.structural:
            lighting = np.clip(intensity / np.maximum(base_intensity, 0.025), 0, 2.0)
            if self.opts.depth:
                lighting *= 0.65 + 0.35 * height
            ink = structural_color.astype(np.float32)
            lighting = np.minimum(lighting, 255 / np.maximum(ink.max(axis=2), 1))
            color = np.rint(ink * lighting[..., None]).astype(np.uint8)
            if self.opts.monochrome:
                gray = np.rint(color @ np.array([0.2126, 0.7152, 0.0722])).astype(np.uint8)
                color = np.repeat(gray[..., None], 3, axis=2)
        elif self.light_wave:
            if self.opts.monochrome:
                color = np.rint(intensity[..., None] * 255).astype(np.uint8)
            else:
                # Usa o RGB da amostra que definiu o glifo, inclusive
                # para reflexos neutros; luminância não define o matiz.
                index = light.argmax(axis=2)
                color = np.take_along_axis(tiles, index[..., None, None], axis=2)[:, :, 0]
                # Limita o ganho pela cor mais forte para preservar o matiz.
                gain = np.minimum(gain, 255 / np.maximum(color.max(axis=2), 1).astype(float))
                color = np.rint(color * gain[..., None]).astype(np.uint8)
                if self.opts.depth:
                    # A profundidade age só na cor. Se ela também
                    # comesse a densidade do glifo, um rosto escuro
                    # contra fundo claro vira uma mancha.
                    color = np.rint(color * (0.45 + 0.55 * height)[..., None]).astype(np.uint8)
        elif self.opts.folds or self.reflection or self.opts.ember_eye:
            index = light.argmax(axis=2)
            color = np.take_along_axis(tiles, index[..., None, None], axis=2)[:, :, 0]
        else:
            color = self.palette[np.rint(intensity * 255).astype(int)]
        intensity, color, ember = self.apply_highlights(tiles, height, peak, intensity, color, now)
        return light, intensity, color, ember

    def apply_highlights(self, tiles, height, peak, intensity, color, now):
        ember = None
        if self.opts.volumetrica:
            gx = np.gradient(height, axis=1) if self.cols > 1 else np.zeros_like(height)
            gy = np.gradient(height, axis=0) if self.rows > 1 else np.zeros_like(height)
            nx = -gx * 10.0
            ny = -gy * 10.0
            inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
            lambert = np.clip((nx * LIGHT[0] + ny * LIGHT[1] + LIGHT[2]) * inv, 0, 1)
            # Relevo suave: o lado oposto à luz escurece, mas nunca
            # chega a preto (antes o multiplicador podia ficar negativo).
            scale = np.clip(1.0 + 0.85 * (lambert - 0.668), 0.65, 1.5)
            scale = np.minimum(scale, 255.0 / np.maximum(color.max(axis=2), 1))
            color = np.rint(np.clip(color * scale[..., None], 0, 255)).astype(np.uint8)
            rim = (1.0 - inv) ** 2 * np.clip(0.35 + 0.9 * lambert, 0, 1)
            color = np.rint(
                np.clip(
                    color + (np.array([255, 240, 210]) - color) * (0.55 * rim[..., None]),
                    0,
                    255,
                )
            ).astype(np.uint8)
            intensity = np.clip(intensity * (1.0 + 0.4 * (lambert - 0.5)), 0.8, 1.15)
        if self.reflection:
            phase = (now / self.reflection_period) % 1
            distance = self.reflection_axis - (1.65 * phase - 0.20)
            streak = np.exp(-0.5 * (distance / 0.023) ** 2)
            halo = np.exp(-0.5 * (distance / 0.06) ** 2)
            highlights = smooth((peak - 55) / 135)
            shine = highlights * np.minimum(0.95, 0.67 * streak + (0.14 + 0.3 * self.flecks) * halo)
            color = np.rint(color + (np.array([255, 244, 220]) - color) * shine[..., None]).astype(
                np.uint8
            )
            intensity += (1 - intensity) * shine
        if self.opts.ember_eye:
            phase = TAU * now / self.opts.seconds
            sweep = (0.5 + 0.5 * np.cos(self.eye_angle - 5 * phase)) ** 3
            breath = (0.5 + 0.5 * math.cos(5 * phase)) ** 2
            red, green, _ = tiles.mean(axis=2).astype(float).transpose(2, 0, 1)
            warmth = smooth((red - green - 12) / 60)
            ember = self.iris * (0.4 + 0.6 * warmth) * (0.08 + 0.12 * breath + 0.80 * sweep)
            copper = np.array([255, 208, 112])
            color = np.rint(color + (copper - color) * ember[..., None]).astype(np.uint8)
            intensity += (1 - intensity) * ember
        return intensity, color, ember

    def edge_glyphs(self, light, intensity, height):
        glyphs = np.rint(np.clip(intensity, 0, 1) * (len(self.ramp) - 1)).astype(int)
        # Segue a tangente de bordas locais; regiões suaves usam a rampa tonal.
        tl, tr, bl, br = light.transpose(2, 0, 1)
        dx = (tr - tl + br - bl) / 2
        dy = (bl - tl + br - tr) * (self.cw / self.ch) / 2
        edge = np.hypot(dx, dy) > 22
        if self.opts.depth:
            edge &= height > 0.18
        stroke = np.where(
            abs(dx) > 2 * abs(dy),
            0,
            np.where(abs(dy) > 2 * abs(dx), 1, np.where(dx * dy < 0, 2, 3)),
        )
        glyphs[edge] = len(self.ramp) + stroke[edge]
        return glyphs

    def render_base(self, prepared, now, count):
        photo, tiles, height = self.transform_input(prepared, now)
        ink = None
        if self.structural:
            glyphs = self.engine.select(tiles)
            ink = self.engine.grade(tiles, self.opts.gamma)
            tiles = (
                tiles.reshape(self.rows, self.cols, 2, 2, 2, 2, 3)
                .mean(axis=(3, 5))
                .reshape(self.rows, self.cols, 4, 3)
            )
        light, intensity, color, ember = self.shade(tiles, height, ink, now, count)
        if not self.structural:
            glyphs = self.edge_glyphs(light, intensity, height)
        if self.opts.decode:
            left = min(now, self.opts.seconds - now)
            if left < 1.2:
                frac = 1 - left / 1.2
                rnd = np.random.default_rng(count).random((self.rows, self.cols)) < frac
                glyphs[rnd] = np.random.default_rng(count + 7).integers(
                    0, len(self.ramp) + len(self.strokes), int(rnd.sum())
                )
        if self.swarm:
            glyphs, color = self.swarm.sample(
                glyphs, color, now * self.opts.speed / self.opts.seconds, self.opts.intensity_scale
            )
        bg = self.bg_flat
        alpha_scale = None
        if self.opts.twinkle:
            wave = np.sin(
                TAU * (self.twinkle_cycles * now / self.opts.seconds + self.twinkle_phase)
            )
            # Fica visível na maior parte do ciclo e apaga num trecho curto.
            level = np.clip((wave + 0.22) / 0.85, 0.0, 1.0)
            level = level * level * (3.0 - 2.0 * level)
            # Sem sumir por completo: preserva a leitura do rosto.
            alpha_scale = 0.45 + 0.55 * level
        art = compose_video_glyphs(
            glyphs,
            self.masks,
            color,
            bg,
            self.rows,
            self.cols,
            self.cw,
            self.ch,
            self.opts.supersample,
            self.clip_w,
            self.clip_h,
            self.opts.bloom if self.structural else 0.0,
            photo,
            self.opts.background_opacity,
            alpha_scale,
        )
        if self.opts.ember_eye:
            # Ilumina também os intervalos entre glifos: a volta da brasa
            # precisa continuar legível quando o vídeo é visto no celular.
            glow = Image.fromarray(np.rint(ember * 180).astype(np.uint8))
            bounds = glow.getbbox()
            if bounds:
                x0, y0, x1, y1 = bounds
                box = (
                    round(x0 * self.clip_w / self.cols),
                    round(y0 * self.clip_h / self.rows),
                    round(x1 * self.clip_w / self.cols),
                    round(y1 * self.clip_h / self.rows),
                )
                region = art.crop(box)
                glow = glow.crop(bounds).resize(region.size, Image.Resampling.BILINEAR)
                flame = ImageOps.colorize(glow, "black", "#ff9430")
                art.paste(ImageChops.screen(region, flame), box[:2])
        return art

    def composite_effects(self, art, now, count):
        if self.opts.pulse:
            gain = 1 + 0.7 * (pulse_at(now) - 1)
            table = [min(255, int(value * gain)) for value in range(256)] * 3
            art = art.point(table)
        if self.opts.blood_tear:
            draw_blood_tear(art, now / self.opts.seconds)
        if self.opts.live_tear:
            animate_blood_tear(art, now / self.opts.seconds)
        if self.opts.folds:
            art = fold_print(art, now / self.opts.seconds)
        if self.opts.orbital:
            draw_comets(art, now / self.opts.seconds)
        if self.opts.diamond_pave:
            draw_diamond_pave(art, now)
        if self.stars is not None:
            draw_star_rain(art, self.stars, now, self.opts.seconds)
        if self.echo:
            art = self.echo.apply(art, now / self.opts.seconds)
        if self.heart:
            self.heart.apply(art, now / self.opts.seconds)
        if self.opts.vhs:
            art = vhs_frame(art, now, count, self.opts.seconds, self.total_frames)
        return art

    def render(self, prepared, count):
        now = count * self.frame_seconds
        if self.cached_art is None:
            art = self.render_base(prepared, now, count)
            if self.cache_base:
                self.cached_art = art
        else:
            art = self.cached_art
        if self.post_effects:
            art = self.composite_effects(art.copy(), now, count)
        self.canvas.paste(art, self.clip_xy)
        if self.opts.live_tear or self.opts.blood_tear:
            hl = int(HL_START) % len(self.src)
        elif self.opts.perfect_loop:
            scroll = 0.5 - 0.5 * math.cos(TAU * count / self.total_frames)
            hl = round(HL_START + HL_RATE * self.opts.seconds * scroll / (2 * BAR)) % len(self.src)
        else:
            hl = int(HL_START + HL_RATE * count * self.frame_seconds / BAR) % len(self.src)
        if not self.opts.no_panel and hl != self.last_highlight:
            draw_panel(self.canvas, self.panel_y, self.panel_scale, self.fonts, hl, self.src)
            self.last_highlight = hl
        frame = (
            matrix_frame(
                self.canvas,
                now,
                self.matrix_font,
                self.rain,
                bottom=None if self.opts.no_panel else self.panel_y,
                seconds=self.opts.seconds,
            )
            if self.opts.matrix
            else self.canvas
        )
        if self.opts.perfect_loop:
            # Fecha também efeitos não periódicos, vídeo e histerese dos glifos.
            if self.first_frame is None:
                self.first_frame = frame.copy()
            fade = max(1, min(round(0.8 / self.frame_seconds), self.total_frames // 8))
            remaining = max(0, self.total_frames - 1 - count)
            if self.total_frames >= 4 and remaining < fade:
                frame = Image.blend(self.first_frame, frame, float(smooth(remaining / fade)))
        return frame

    def frames(self, stream):
        if self.still_image:
            prepared = repeat(self.prepare_input(stream.read(self.size)), self.total_frames)
        else:
            prepared = map(self.prepare_input, iter(lambda: stream.read(self.size), b""))
        for index, item in enumerate(prepared):
            yield self.render(item, index)


class MotionRenderer(ClipRenderer):
    """Cenas ASCII de oito compassos com painel e contador musical."""

    def musical_phase(self, index):
        return (index % self.total_frames) / self.total_frames

    def finish_art(self, art, index):
        return art

    def frames(self, stream):
        _, tiles, _ = self.prepare_input(stream.read(self.size))
        tiles = tiles.astype(np.float32)
        start = self.src.index(f"class {type(self).__name__}(MotionRenderer):")
        # Aquecer o histórico com o fim do ciclo evita congelar na emenda.
        for i in range(-16, self.total_frames):
            phase = self.musical_phase(i)
            glyphs, color, alpha = self.layers(tiles, phase)
            if i < 0:
                continue
            art = compose_video_glyphs(
                glyphs, self.masks, color, self.bg_flat, self.rows, self.cols, self.cw, self.ch,
                self.opts.supersample, self.clip_w, self.clip_h, self.opts.bloom, alpha_scale=alpha,
            )
            self.canvas.paste(self.finish_art(art, i), self.clip_xy)
            draw = ImageDraw.Draw(self.canvas)
            beat = int(phase * 32)
            label(draw, (48, 48), f"{self.opts.bpm:.0f} bpm   bar {beat // 4 + 1}  beat {beat % 4 + 1}", self.hud, 1)
            label(draw, (700, 48), self.title, self.hud, 1)
            hl = start + round(36 * (1 - math.cos(TAU * phase)))
            if hl != self.last_highlight:
                draw_panel(self.canvas, self.panel_y, self.panel_scale, self.fonts, hl, self.src)
                self.last_highlight = hl
            yield self.canvas


class SupernovaRenderer(MotionRenderer):
    """Oito compassos de luz radial para a fotografia da supernova."""

    def __init__(self, probe):
        opts = ClipOptions(
            width=1080, seconds=8 * BAR, fps=25, cell_width=6, cell_height=10,
            adaptive=True, black_background=True, twinkle=True, bloom=0.4, gamma=0.71,
        )
        super().__init__(opts, probe)
        self.hud = load_font(21)
        self.title = "supernova.in.motion"
        self.cx, self.cy = 0.508, 0.434
        y, x = np.indices((self.rows, self.cols), dtype=np.float32)
        dx = (x + 0.5) / self.cols - self.cx
        dy = ((y + 0.5) / self.rows - self.cy) * self.clip_h / self.clip_w
        self.radius = np.hypot(dx, dy)
        self.angle = np.arctan2(dy, dx)
        self.seeds = np.random.default_rng(125).random((165, 4))

    def layers(self, tiles, phase):
        # A frente de luz avança a cada compasso; os filamentos respiram mais devagar.
        r, theta = self.radius, self.angle
        pulse = (0.5 + 0.5 * np.cos(TAU * (32 * phase - 3 * r))) ** 5
        front = np.exp(-(((8 * phase - 1.55 * r + 0.5) % 1 - 0.5) / 0.105) ** 2)
        flow = np.sin(TAU * (4 * phase - 2.8 * r) + 0.6 * np.sin(7 * theta))
        shift = (1.5 * flow - 1.9 * front - 0.6 * pulse) * smooth(r / 0.09) * np.exp(-2 * r)
        moving = warp_cells(tiles, shift * np.cos(theta), shift * np.sin(theta) * self.cw / self.ch)
        gain = 0.93 + 0.16 * flow + 0.95 * front + 0.58 * pulse * np.exp(-8 * r)
        moving = np.clip(moving * gain[..., None, None], 0, 255)
        glyphs = self.engine.select(moving)
        color = self.engine.grade(moving, self.opts.gamma)
        peak = (moving @ self.engine.luma).max(axis=2) / 255
        glyphs[peak < 0.105] = 0
        wave = np.sin(TAU * (self.twinkle_cycles * phase + self.twinkle_phase))
        alpha = 1 - 0.65 * (1 - smooth(peak / 0.42)) * (0.5 + 0.5 * wave)
        # Faíscas formadas apenas por caracteres; preserva os glifos da foto.
        for angle, seed, speed, tint in self.seeds:
            age = (seed + phase * (3 + int(4 * speed))) % 1
            radius = 0.045 + age ** 1.45 * 0.68
            x = int((self.cx + radius * math.cos(TAU * angle)) * self.cols)
            y = int((self.cy + radius * math.sin(TAU * angle) * self.clip_w / self.clip_h) * self.rows)
            if 0 <= x < self.cols and 0 <= y < self.rows and glyphs[y, x] == 0:
                glyphs[y, x] = self.ramp.index("*" if speed > 0.72 else ".")
                hue = (255, 157, 69) if tint < 0.46 else (129, 183, 255)
                color[y, x] = np.array(hue) * math.sin(math.pi * age)
                alpha[y, x] = 1
        return glyphs, color, alpha


class MaskRenderer(MotionRenderer):
    """Reflexos de aço e ouro sobre a grade fixa do retrato."""

    title = "doom.in.motion"

    def __init__(self, probe, *, materialize=False):
        super().__init__(ClipOptions(
            width=1080, seconds=8 * BAR, fps=25, cell_width=6, cell_height=10,
            adaptive=True, black_background=True, bloom=0.32, gamma=0.64,
        ), probe)
        self.hud = load_font(21)
        y, x = np.indices((self.rows, self.cols), dtype=np.float32)
        self.x, self.y = (x + .5) / self.cols, (y + .5) / self.rows
        self.materialize = materialize
        if materialize:
            self.prepare_reveal()

    def prepare_reveal(self):
        # Contorno interno do capuz na foto de referência, em coordenadas normalizadas.
        outline = [
            (.15, .69), (.18, .61), (.21, .53), (.23, .42), (.27, .35),
            (.34, .30), (.46, .24), (.54, .22), (.61, .23), (.75, .28),
            (.78, .35), (.77, .49), (.72, .64), (.63, .72), (.54, .80),
            (.40, .80), (.31, .75), (.23, .74),
        ]
        area = Image.new("L", (self.cols, self.rows))
        ImageDraw.Draw(area).polygon(
            [(round(u * self.cols), round(v * self.rows)) for u, v in outline], fill=255
        )
        self.face = np.asarray(area) > 0
        rng = np.random.default_rng(419)
        self.seed = rng.random(self.face.shape)
        stagger = rng.uniform(-.037, .037, (1, self.cols))
        self.arrival = (self.y - .22) / .58 + stagger + .07 * (self.seed - .5)
        self.symbols = np.array([self.ramp.index(c) for c in "0x+*#=<>:;I"])

    def reveal(self, glyphs, color, phase):
        # Montagem em dois compassos, desmontagem nos últimos seis tempos.
        progress = min(1., phase * 4, (1 - phase) * 32 / 6)
        if progress >= 1:
            return glyphs, color, None
        edge = 1.32 * progress - .18
        age = edge - self.arrival
        alpha = np.ones_like(self.x)
        alpha[self.face] = smooth((age[self.face] + .03) / .12)

        # O código provisório se resolve em caracteres da própria máscara.
        band = self.face & (age > -.16) & (age < .07)
        noise = self.seed[band]
        tick = int(progress * 48)
        indices = (noise * 1000).astype(int) + tick
        glyphs[band] = self.symbols[indices % len(self.symbols)]
        density = smooth((age[band] + .16) / .20)
        alpha[band] = density * (.45 + .55 * noise)
        color[band] = np.array([72, 197, 255]) + density[:, None] * [158, 55, 0]

        # Fragmentos de ASCII convergem de ambos os lados para a linha de montagem.
        rows, cols = np.where(self.face & (age > -.32) & (age < 0) & (self.seed > .87))
        flight = -age[rows, cols] / .32
        side = np.sign(cols - .46 * self.cols)
        xx = cols + np.rint(side * 21 * flight**2).astype(int)
        yy = rows + np.rint(8 * flight).astype(int)
        valid = (xx >= 0) & (xx < self.cols) & (yy >= 0) & (yy < self.rows)
        xx, yy, flight = xx[valid], yy[valid], flight[valid]
        free = self.face[yy, xx] & (alpha[yy, xx] < .25)
        dst = yy[free], xx[free]
        glyphs[dst] = self.symbols[(rows[valid][free] + tick) % len(self.symbols)]
        color[dst] = (124, 211, 255)
        alpha[dst] = np.sin(math.pi * flight[free]) * min(1., progress * 10)
        return glyphs, color, alpha

    def prepare_input(self, data):
        photo, tiles, field = super().prepare_input(data)
        # Retira a marca vertical da captura junto à borda direita.
        tiles = tiles.copy()
        strip = (self.x > .97) & (self.y > .30) & (self.y < .41)
        tiles[strip] = np.roll(tiles, 6, axis=1)[strip]
        rgb = tiles.mean(axis=2).astype(np.float32) / 255
        red, green, blue = rgb.transpose(2, 0, 1)
        self.steel = smooth((blue - green + .004) / .055) * smooth((blue - .08) / .2)
        self.gold = smooth((red - blue) / .22) * (self.y > .73)
        hood = smooth((green - red) / .08) * smooth((green - blue) / .04)
        base = np.clip(tiles * (1 + .65 * hood[..., None, None]), 0, 255)
        return photo, base, field

    def layers(self, tiles, phase):
        # Faixas diagonais estreitas deslizam sobre as facetas da máscara.
        axis = self.x + .29 * self.y + .035 * np.sin(19 * self.y)
        distance = axis - (1.15 * ((4 * phase + .08) % 1) - .12)
        silver = self.steel * np.exp(-((distance / .056) ** 2))
        along = self.x + .21 * np.sin(10 * self.y)
        glint = self.gold * np.exp(-(((along + 8 * phase) % 1 - .5) / .062) ** 2)
        light = silver[..., None] * np.array([100, 133, 150], dtype=np.float32)
        light += glint[..., None] * np.array([78, 113, 174], dtype=np.float32)
        lit = np.minimum(255, tiles + light[..., None, :])
        glyphs = self.engine.select(lit)
        color = self.engine.grade(lit, self.opts.gamma)
        # Pequenos brilhos em cruz nos rebites e na corrente, desenhados com glifos.
        for j, (x, y) in enumerate(((.29, .361), (.266, .61), (.45, .76), (.91, .805),
                                    (.30, .94), (.73, .95), (.52, .98), (.377, .463))):
            age = ((phase * 4 - j / 8 + .5) % 1 - .5) * 8
            if abs(age) >= 1:
                continue
            shine = math.cos(age * math.pi / 2) ** 2
            for dx, dy, char in ((0, 0, "*"), (-1, 0, "-"), (1, 0, "-"), (0, 1, "I"), (0, -1, "I")):
                row, col = int(y * self.rows) + dy, int(x * self.cols) + dx
                if shine > .4:
                    glyphs[row, col] = self.ramp.index(char)
                color[row, col] = color[row, col] * (1 - shine) + 255 * shine
        if self.materialize:
            return self.reveal(glyphs, color, phase)
        return glyphs, color, None


class QuartetRenderer(MotionRenderer):
    """Quatro retratos revelados por varreduras de código em tempos alternados."""

    title = "gorillaz.in.motion"

    def __init__(self, probe):
        super().__init__(ClipOptions(
            width=1080, seconds=8 * BAR, fps=25, cell_width=6, cell_height=10,
            adaptive=True, black_background=True, bloom=.14, gamma=.73,
        ), probe)
        self.hud = load_font(21)
        y, x = np.indices((self.rows, self.cols), dtype=np.float32)
        self.x = (x + .5) / self.cols
        self.y = (y + .5) / self.rows
        self.quadrant = (self.x >= .5).astype(int) + 2 * (self.y >= .5)
        rng = np.random.default_rng(125)
        self.seed = rng.random(self.x.shape)
        self.streams = rng.uniform(-.13, .13, (2, self.cols))[self.quadrant // 2, x.astype(int)]
        self.symbols = np.array([self.ramp.index(c) for c in "0x+*#=<>:;I"])

    def prepare_input(self, data):
        photo, tiles, field = super().prepare_input(data)
        # Reconstruir as quatro cores por trás dos personagens a partir da própria imagem.
        samples = tiles.mean(axis=2)
        corners = [(3, 3), (3, -4), (self.rows // 2 + 3, 2), (self.rows // 2 + 3, -3)]
        palette = np.array([samples[r, c] for r, c in corners], dtype=np.float32)
        self.back = palette[self.quadrant]
        self.logo = ((self.y > .422) & (self.y < .57) & (self.x > .23) & (self.x < .79)
                     & ((tiles.min(axis=-1) > 213).mean(axis=-1) > .25))
        self.portrait = (np.linalg.norm(samples - self.back, axis=2) > 35) & ~self.logo
        return photo, tiles, field

    def layers(self, tiles, phase):
        beat = phase * 32
        delay = self.quadrant * 2
        # Cada retrato começa dois tempos depois do anterior. Saída na ordem inversa.
        clock = min(beat, (32 - beat) * 1.65)
        line = (clock - delay) / 2.7 - .22
        age = line - ((self.y * 2) % 1 + self.streams + .1 * (self.seed - .5))
        visible = smooth((age + .02) / .12)
        visible[~self.portrait] = 1
        # Reflexo diagonal suave durante a exposição completa, sem pulsação.
        axis = self.x + .24 * self.y
        shimmer = np.exp(-((axis - (1.7 * ((phase * 4) % 1) - .22)) / .07) ** 2)
        light = (.31 + .54 * shimmer) * self.portrait
        lit = np.minimum(255, tiles * (1 + light[..., None, None]))
        shown = self.back[..., None, :] + visible[..., None, None] * (lit - self.back[..., None, :])
        glyphs = self.engine.select(shown)
        color = self.engine.grade(shown, self.opts.gamma)
        alpha = np.ones_like(self.x)
        # As linhas de código se agrupam e assumem a forma e a cor do retrato.
        trail = (age > -.25) & (age < .09) & self.portrait & (clock > .2)
        density = smooth((age + .25) / .24)
        active = trail & (self.seed < density)
        indices = (self.seed[active] * 1000).astype(int) + int(clock * 7)
        glyphs[active] = self.symbols[indices % len(self.symbols)]
        color[active] = .25 * self.back[active] + 190
        alpha[trail & ~active] = .55
        color[self.logo] = 255
        glyphs[self.logo] = self.ramp.index("@")
        return glyphs, color, alpha


class PopPortraitRenderer(MotionRenderer):
    """Revela os quatro quadros da ilustração sob a assinatura branca."""

    title = "gorillaz.in.motion"

    def __init__(self, probe, audio=None):
        self.synced = audio is not None
        if self.synced:
            self.measure_beats(audio)
        fps = 30 if self.synced else 25
        seconds = self.beat_frames[-1] / fps if self.synced else 8 * BAR
        super().__init__(ClipOptions(
            width=1080, seconds=seconds, fps=fps, bpm=32 * 60 / seconds,
            cell_width=6, cell_height=10,
            adaptive=True, black_background=True, bloom=.22, gamma=.68,
        ), probe)
        self.hud = load_font(21)
        y, x = np.indices((self.rows, self.cols), dtype=np.float32)
        x, y = (x + .5) / self.cols, (y + .5) / self.rows
        lower = y > .58
        right = x > .5
        self.panel = 2 * lower + right
        self.portrait = (y > .26) & (y < .91) & (x > .04) & (x < .955)
        rng = np.random.default_rng(419)
        self.seed = rng.random(x.shape)
        self.symbols = np.array([self.ramp.index(c) for c in "0x+*#=<>:;I"])
        self.tint = np.array([(107, 195, 255), (255, 211, 70),
                              (255, 57, 137), (126, 255, 201)])[self.panel]
        # A frente de caracteres acompanha a altura de cada quadro.
        local_y = (y - np.where(lower, .585, .263)) / .31
        stagger = rng.uniform(-.08, .08, (2, self.cols))
        self.arrival = local_y + stagger[lower.astype(int), np.arange(self.cols)]
        self.axis = x + .24 * y

    def measure_beats(self, audio):
        # DARE, 1:50: localizar cada ataque grave perto da grade de 120 BPM.
        cmd = ["ffmpeg", "-v", "error", "-i", str(audio), "-af", "atrim=start=109:end=127",
               "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]
        pcm = np.frombuffer(subprocess.check_output(cmd), np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(pcm, 512)[::32]
        spectrum = np.abs(np.fft.rfft(windows * np.hanning(512)))[:, 3:13]
        energy = np.log1p(3 * spectrum)
        flux = np.maximum(energy[5:] - energy[:-5], 0).mean(axis=1)
        onset = np.convolve(np.pad(flux, (5, 0)), np.ones(6), "same")
        times = np.arange(len(onset)) * .002 + .016 - 1
        peaks = [np.argmax(onset * (abs(times - n * .499) < .045)) for n in range(33)]
        self.beat_frames = np.rint(times[peaks] * 30).astype(int)
        self.beat_frames[0] = 0
        self.accents = .68 + .32 * np.clip(onset[peaks] / np.percentile(onset[peaks], 90), 0, 1)
        self.accents[-1] = self.accents[0]

    def musical_phase(self, index):
        if not self.synced:
            return super().musical_phase(index)
        return np.interp(index % self.total_frames, self.beat_frames, np.arange(33)) / 32

    def finish_art(self, art, index):
        if not self.synced:
            return art
        # Ataque curto e retorno suave: apenas a faixa com o nome se move.
        delta = index - self.beat_frames
        envelope = np.exp(-np.abs(delta) / np.where(delta < 0, 1.05, 4.2))
        peak = float(np.max(envelope * self.accents))
        scale = .919 + .112 * peak
        bottom = round(self.clip_h * .26)
        logo = art.crop((0, 0, self.clip_w, bottom))
        width, height = round(logo.width * scale), round(logo.height * scale)
        logo = logo.resize((width, height), Image.Resampling.LANCZOS)
        logo = logo.point([min(255, round(v * (.85 + peak * .63))) for v in range(256)] * 3)
        glow = logo.filter(ImageFilter.GaussianBlur(5))
        logo = ImageChops.screen(logo, Image.blend(Image.new("RGB", logo.size), glow, peak * .63))
        art.paste("black", (0, 0, self.clip_w, bottom))
        art.paste(logo, ((self.clip_w - width) // 2, bottom - height))
        return art

    def layers(self, tiles, phase):
        beat = phase * 32
        clock = min(beat, (32 - beat) * 1.6)
        travel = (clock - 2 * self.panel) / 2.6 - .38
        age = travel - self.arrival
        alpha = np.where(self.portrait, smooth((age + .04) / .14), 1.)
        # Um reflexo estreito percorre a página durante a exposição dos retratos.
        distance = self.axis - (1.7 * ((phase * 4) % 1) - .22)
        sheen = np.exp(-((distance / .055) ** 2))
        ink = np.minimum(255, tiles * (1 + .48 * sheen[..., None, None]))
        glyphs = self.engine.select(ink)
        color = self.engine.grade(ink, self.opts.gamma)
        color = np.minimum(255, color.astype(np.float32) * 1.22).astype(np.uint8)
        glyphs[tiles.max(axis=(2, 3)) < 23] = 0
        density = smooth((age + .23) / .26)
        band = self.portrait & (age < .08) & (self.seed < density)
        tick = int(clock * 8)
        glyphs[band] = self.symbols[((self.seed[band] * 1000).astype(int) + tick) % len(self.symbols)]
        color[band] = self.tint[band] + (255 - self.tint[band]) * density[band, None] ** 5
        alpha[band] = density[band]
        return glyphs, color, alpha


def raw_encoder(width, height, fps):
    return [
        "ffmpeg",
        "-v",
        "error",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]


def video_codec(output, crf):
    if output.suffix.lower() == ".webp":
        return ["-an", "-c:v", "libwebp_anim", "-quality", "85", "-loop", "0"]
    return ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def run_pipeline(source, output, renderer):
    opts = renderer.opts
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = pathlib.Path(tmp) / output.name
        visual = source
        if renderer.heart:
            visual = pathlib.Path(tmp) / "mao.png"
            prepare_heart_plate(source, visual)
        elif opts.blood_tear and renderer.still_image and has_reference_tear(source):
            visual = pathlib.Path(tmp) / "retrato_sem_gota.png"
            prepare_tear_plate(source, visual)
        duration = ["-t", str(opts.seconds)]
        loop = (
            ["-loop", "1", "-framerate", str(opts.fps)]
            if renderer.still_image
            else ["-stream_loop", "-1"]
        )
        scale = f"fps={opts.fps},scale={renderer.decode_w}:{renderer.decode_h}:flags=lanczos"
        decode = [
            "ffmpeg",
            "-v",
            "error",
            "-filter_threads",
            "1",
            *loop,
            "-i",
            str(visual),
            "-map",
            "0:v:0",
            *duration,
            "-vf",
            scale,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
        ]
        if renderer.still_image:
            decode.extend(["-frames:v", "1"])
        decode.append("pipe:1")
        encode = raw_encoder(opts.width, renderer.height, opts.fps)
        if not renderer.still_image and output.suffix.lower() != ".webp":
            encode.extend(
                [
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                ]
            )
        encode.extend([*duration, *video_codec(output, 15)])
        if opts.monochrome:
            encode.extend(["-vf", "hue=s=0"])
        encode.append(str(result))
        progress = Progress(renderer.total_frames)
        count = 0
        with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader:
            try:
                with subprocess.Popen(encode, stdin=subprocess.PIPE) as writer:
                    for count, frame in enumerate(renderer.frames(reader.stdout), 1):
                        writer.stdin.write(frame.tobytes())
                        progress.update(count)
            finally:
                reader.stdout.close()
        if reader.returncode or writer.returncode or not count:
            raise ValueError("Não foi possível converter o clipe.")
        result.replace(output)
    print(f"ok: {output} ({count} quadros ASCII)")


def convert_clip(source, output, opts: ClipOptions):
    """Publica o vídeo somente após a conclusão do decoder e do encoder."""
    if not source.is_file() or source.resolve() == output.resolve():
        raise ValueError("Escolha uma entrada existente e uma saída diferente.")
    if output.suffix.lower() not in VIDEO_EXT + (".webp",):
        raise ValueError("Use --out com extensão .mp4, .mov, .mkv ou .webp.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise ValueError("A conversão de clipes requer ffmpeg e ffprobe no PATH.")
    with decoder_input(source, opts.fps) as decoded:
        renderer = ClipRenderer(opts, probe_source(decoded))
        run_pipeline(decoded, output, renderer)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Gerador de vídeos ASCII a partir de imagens e vídeos.")
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--width", type=int, help="substitui a resolução padrão de 1080 x 1920")
    size.add_argument(
        "--full-hd", action="store_true", help="Full HD vertical (1080 x 1920, padrão)"
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=pathlib.Path, help="imagem ou vídeo de entrada")
    source.add_argument("--batch", type=pathlib.Path, help="pasta de entrada para conversão em lote")
    ap.add_argument(
        "--monocromatico",
        action="store_true",
        help="anima a entrada em tons de cinza com uma onda de luz",
    )
    ap.add_argument(
        "--onda-de-luz",
        action="store_true",
        help="anel de luz que se expande e desaparece nas cores originais da entrada",
    )
    ap.add_argument(
        "--chuva-de-estrelas",
        action="store_true",
        help="estrelas caindo sobre a imagem ou clipe de entrada",
    )
    ap.add_argument(
        "--diamantes",
        action="store_true",
        help="cravejado de diamantes fixos com reflexos animados",
    )
    ap.add_argument(
        "--orbital",
        action="store_true",
        help="ondas nos caracteres e cometas orbitando a esfera da capa",
    )
    ap.add_argument(
        "--dobradura",
        action="store_true",
        help="lâminas animadas revelam uma gravura no verso da capa",
    )
    ap.add_argument(
        "--reflexo", action="store_true", help="reflexos oblíquos nas áreas claras da imagem"
    )
    ap.add_argument(
        "--reflexo-circular", action="store_true", help="anel de reflexo do centro até as bordas"
    )
    ap.add_argument("--vhs", action="store_true", help="textura animada de fita VHS sobre a arte")
    ap.add_argument(
        "--pulso", action="store_true", help="respiração lenta do brilho (ciclo de 3,2 s)"
    )
    ap.add_argument(
        "--cintilar",
        action="store_true",
        help="caracteres sumindo e aparecendo (cintilação por célula)",
    )
    ap.add_argument(
        "--crt", action="store_true", help="scanlines, vinheta e rastro de fósforo entre quadros"
    )
    ap.add_argument(
        "--decodificar",
        action="store_true",
        help="a imagem se resolve a partir de glifos aleatórios",
    )
    ap.add_argument(
        "--profundidade",
        action="store_true",
        help="dá volume: paralaxe entre perto e longe, com o fundo recuando na cor",
    )
    ap.add_argument(
        "--volumetrica",
        action="store_true",
        help="luz direcional simulada: relevo pela altura, sombra e rim light",
    )
    ap.add_argument(
        "--emergir",
        action="store_true",
        help="o sujeito nasce do fundo no início e se desfaz no fim, fechando o loop",
    )
    ap.add_argument(
        "--structural",
        "--ascii-hd",
        action="store_true",
        help="motor 4.0: correspondência geométrica e luz independente",
    )
    ap.add_argument(
        "--ascii-v5",
        "--adaptive",
        action="store_true",
        help="motor 5.0: geometria e estabilidade adaptativas",
    )
    ap.add_argument(
        "--cell-width", type=int, default=VIDEO_CELL_W, help="largura do glifo em pixels"
    )
    ap.add_argument(
        "--cell-height", type=int, default=VIDEO_CELL_H, help="altura do glifo em pixels"
    )
    ap.add_argument(
        "--no-panel",
        action="store_true",
        help="remove o painel inferior (por padrão ocupa 30%% da altura)",
    )
    ap.add_argument(
        "--black-background", action="store_true", help="fundo preto para a conversão de vídeo"
    )
    ap.add_argument(
        "--gamma", type=float, default=0.78, help="gamma estrutural; menor clareia sombras"
    )
    ap.add_argument(
        "--temporal",
        type=float,
        default=0.025,
        help="histerese geométrica entre quadros (0 desliga)",
    )
    ap.add_argument(
        "--bloom-hd", type=float, default=0.25, help="intensidade de bloom seletivo, 0 desliga"
    )
    ap.add_argument(
        "--hybrid",
        action="store_true",
        help="mantém a fotografia atrás dos caracteres; ativa o modo estrutural",
    )
    ap.add_argument(
        "--background-opacity",
        type=float,
        default=None,
        help="opacidade da fotografia (0 a 1); ativa o modo estrutural",
    )
    ap.add_argument(
        "--supersample", type=int, choices=(1, 2, 3), default=2, help="resolução interna dos glifos"
    )
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument(
        "--seconds", type=float, default=19, help="duração do vídeo em segundos (padrão: 19)"
    )
    ap.add_argument("--out", default=None, help="arquivo de saída (.mp4, .mov, .mkv, .webp) ou pasta para --batch")
    ap.add_argument(
        "--iris-de-brasa",
        action="store_true",
        help="reflexo de cobre na íris do retrato de olho vermelho",
    )
    ap.add_argument(
        "--lagrima-de-sangue",
        action="store_true",
        help="gota carmesim que escorre do canto interno do olho do retrato",
    )
    ap.add_argument(
        "--lagrima-viva",
        action="store_true",
        help="ondula só a lágrima pintada do retrato, sem mover o resto",
    )
    ap.add_argument(
        "--matrix",
        action="store_true",
        help="grade verde fosforescente e chuva digital de glifos sobre o quadro",
    )
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument(
        "--gerador",
        action="store_true",
        help="usa a imagem como relevo do campo matemático do gerador",
    )
    modes.add_argument(
        "--gerador-dinamico",
        action="store_true",
        help="recalcula as correntes, o ponto de fuga e o pulso musical por quadro",
    )
    modes.add_argument(
        "--gerador-organico",
        action="store_true",
        help="orienta o fluxo pelos contornos e pelo contraste da imagem",
    )
    ap.add_argument(
        "--intensidade", type=float, default=1.0, help="força do gerador e partículas (0 a 3)"
    )
    ap.add_argument(
        "--velocidade", type=float, default=1.0, help="velocidade do gerador e partículas (0 a 5)"
    )
    ap.add_argument("--bpm", type=float, default=BPM, help="batidas por minuto do gerador dinâmico")
    ap.add_argument(
        "--loop-perfeito",
        action="store_true",
        help="fecha o ciclo visual com transição suave e rolagem de ida e volta",
    )
    ap.add_argument("--particulas", action="store_true", help="dispersa e reúne os caracteres")
    ap.add_argument(
        "--vento", type=float, default=0.0, help="deslocamento horizontal das partículas (-3 a 3)"
    )
    ap.add_argument("--gravidade", type=float, default=0.0, help="queda das partículas (-3 a 3)")
    ap.add_argument(
        "--turbulencia", type=float, default=1.0, help="dispersão das partículas (0 a 3)"
    )
    ap.add_argument(
        "--eco-do-olho",
        action="store_true",
        help="ondas douradas a partir do olho suspenso acima da mão",
    )
    ap.add_argument("--coracao-3d", action="store_true", help="coração 3D sobre a foto da mão")
    ap.add_argument("--rotacoes", type=int, help="voltas completas do coração (padrão: 1)")
    ap.add_argument("--levitacao", type=float, help="amplitude vertical de 0 a 1 (padrão: 0.5)")
    for effect in ("batimento", "fogo", "brasas"):
        ap.add_argument(
            "--" + effect,
            action=argparse.BooleanOptionalAction,
            help=f"ativa ou desativa {effect} do coração 3D",
        )
    args = ap.parse_args(argv)
    validate(ap, args)
    return ap, args


def validate(ap, args):
    if not args.coracao_3d and any(
        v is not None
        for v in (args.rotacoes, args.levitacao, args.batimento, args.fogo, args.brasas)
    ):
        ap.error("os controles do coração requerem --coracao-3d")
    args.rotacoes = 1 if args.rotacoes is None else args.rotacoes
    args.levitacao = 0.5 if args.levitacao is None else args.levitacao
    if not 0 <= args.levitacao <= 1 or not 0 <= args.rotacoes <= 30:
        ap.error("--levitacao deve ficar entre 0 e 1 e --rotacoes entre 0 e 30")
    if (args.vento, args.gravidade, args.turbulencia) != (0.0, 0.0, 1.0) and not args.particulas:
        ap.error("--vento, --gravidade e --turbulencia requerem --particulas")
    if args.bpm != BPM and not args.gerador_dinamico:
        ap.error("--bpm requer --gerador-dinamico")
    motion = args.gerador or args.gerador_dinamico or args.gerador_organico or args.particulas
    if not motion and (args.intensidade != 1 or args.velocidade != 1):
        ap.error("--intensidade e --velocidade requerem um gerador ou --particulas")
    args.structural = (
        args.structural or args.ascii_v5 or args.hybrid or args.background_opacity is not None
    )
    tuned = (
        args.gamma != 0.78
        or args.temporal != 0.025
        or args.bloom_hd != 0.25
        or args.supersample != 2
    )
    effective_structural = args.structural or args.coracao_3d or motion
    if tuned and not effective_structural:
        print(
            "aviso: --gamma, --temporal, --bloom-hd e --supersample só têm efeito "
            "no modo estrutural; ignorados nesta execução.",
            file=sys.stderr,
        )
    if not 3 <= args.cell_width <= 64 or not 4 <= args.cell_height <= 96:
        ap.error("--cell-width deve estar entre 3 e 64; --cell-height entre 4 e 96")
    opacity = (
        args.background_opacity
        if args.background_opacity is not None
        else (0.12 if args.hybrid else 0.0)
    )
    for name, value, lo, hi in (
        ("intensidade", args.intensidade, 0, 3),
        ("velocidade", args.velocidade, 0, 5),
        ("bpm", args.bpm, 1, 400),
        ("vento", args.vento, -3, 3),
        ("gravidade", args.gravidade, -3, 3),
        ("turbulencia", args.turbulencia, 0, 3),
        ("gamma", args.gamma, 0.1, 3),
        ("temporal", args.temporal, 0, 0.2),
        ("bloom-hd", args.bloom_hd, 0, 1),
        ("background-opacity", opacity, 0, 1),
    ):
        if not math.isfinite(value) or not lo <= value <= hi:
            ap.error(f"--{name} deve estar entre {lo} e {hi}")
    if not 1 <= args.fps <= 240:
        ap.error("--fps deve ficar entre 1 e 240")
    if args.lagrima_viva and args.lagrima_de_sangue:
        ap.error("use --lagrima-viva ou --lagrima-de-sangue, não os dois")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        ap.error("--seconds deve ser finito e positivo")
    args.background_opacity = opacity


def clip_options(args, out_w):
    return ClipOptions(
        width=out_w,
        fps=args.fps,
        seconds=args.seconds,
        monochrome=args.monocromatico,
        light_wave=args.onda_de_luz,
        star_rain=args.chuva_de_estrelas,
        diamond_pave=args.diamantes,
        orbital=args.orbital,
        folds=args.dobradura,
        reflection=args.reflexo,
        circular_reflection=args.reflexo_circular,
        vhs=args.vhs,
        pulse=args.pulso,
        crt=args.crt,
        decode=args.decodificar,
        depth=args.profundidade,
        emerge=args.emergir,
        volumetrica=args.volumetrica,
        structural=args.structural,
        gamma=args.gamma,
        temporal=args.temporal,
        bloom=args.bloom_hd,
        background_opacity=args.background_opacity,
        supersample=args.supersample,
        adaptive=args.ascii_v5,
        cell_width=args.cell_width,
        cell_height=args.cell_height,
        no_panel=args.no_panel,
        black_background=args.black_background,
        twinkle=args.cintilar,
        ember_eye=args.iris_de_brasa,
        blood_tear=args.lagrima_de_sangue,
        live_tear=args.lagrima_viva,
        matrix=args.matrix,
        generator=args.gerador,
        dynamic_generator=args.gerador_dinamico,
        organic_generator=args.gerador_organico,
        intensity_scale=args.intensidade,
        speed=args.velocidade,
        bpm=args.bpm,
        perfect_loop=args.loop_perfeito,
        particles=args.particulas,
        wind=args.vento,
        gravity=args.gravidade,
        turbulence=args.turbulencia,
        eye_echo=args.eco_do_olho,
        heart_3d=args.coracao_3d,
        rotations=args.rotacoes,
        levitation=args.levitacao,
        heartbeat=args.batimento is not False,
        fire=args.fogo is not False,
        sparks=args.brasas is not False,
    )


def run(ap, args):
    out_w = 1080 if args.width is None else max(2, args.width // 2 * 2)
    if args.batch:
        if not args.batch.is_dir():
            ap.error("--batch requer uma pasta existente")
        inputs = sorted(
            f
            for f in args.batch.iterdir()
            if f.is_file()
            and f.suffix.lower()
            in VIDEO_EXT + (".webp", ".jpg", ".jpeg", ".bmp", ".png", ".avi", ".webm")
        )
        if not inputs:
            ap.error("pasta sem entradas compatíveis")
        folder = pathlib.Path(args.out or "saida")
        if folder.resolve() == args.batch.resolve():
            ap.error("escolha uma pasta diferente para a saída do lote")
        folder.mkdir(parents=True, exist_ok=True)
        jobs = [(f, folder / (f.name + "_ascii.mp4")) for f in inputs]
    else:
        jobs = [(args.input, pathlib.Path(args.out or f"{args.input.stem}_ascii.mp4"))]
    opts = clip_options(args, out_w)
    failed = False
    for index, (source, output) in enumerate(jobs, 1):
        if args.batch:
            print(f"[{index}/{len(jobs)}] {source.name}", file=sys.stderr)
        try:
            convert_clip(source, output, opts)
        except (Exception, SystemExit) as exc:
            if not args.batch and not isinstance(
                exc, (OSError, subprocess.SubprocessError, ValueError, SystemExit)
            ):
                raise
            print(f"Erro em {source}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed = True
    if failed:
        sys.exit(1)


def main(argv=None):
    run(*parse_args(argv))


if __name__ == "__main__":
    main()
