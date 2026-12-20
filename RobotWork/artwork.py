"""Cached artwork for the historical-character maze theme."""

from pathlib import Path


ASSET_DIRECTORY = Path(__file__).resolve().parent / "assets"
PORTRAITS = {"blue": "qu_yuan.png", "red": "wang_zhaojun.png"}
DESTINATIONS = {"blue": "chu.png", "red": "han.png"}
_images = {}


def draw_icon(pygame, surface, kind, color, center, size):
    """Scale each PNG once; keep its alpha when drawing at map-cell size."""
    filename = (PORTRAITS if kind == "portrait" else DESTINATIONS)[color]
    key = (filename, size)
    if key not in _images:
        image = pygame.image.load(str(ASSET_DIRECTORY / filename)).convert_alpha()
        _images[key] = pygame.transform.smoothscale(image, (size, size))
    image = _images[key]
    surface.blit(image, image.get_rect(center=(round(center[0]), round(center[1]))))


def draw_cell(pygame, surface, center, items):
    """Keep a destination label and its delivered portrait visible together."""
    x, y = center
    if len(items) == 1:
        kind, color = items[0]
        draw_icon(pygame, surface, kind, color, center, 40 if kind == "destination" else 36)
    elif len(items) == 2:
        for (kind, color), offset in zip(items, (-11, 11)):
            draw_icon(pygame, surface, kind, color, (x + offset, y), 22)
    else:
        # Two people may share a starting cell, including a destination cell.
        for (kind, color), (dx, dy, size) in zip(items, ((0, -10, 24), (-11, 11, 20), (11, 11, 20))):
            draw_icon(pygame, surface, kind, color, (x + dx, y + dy), size)
