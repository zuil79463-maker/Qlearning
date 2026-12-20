"""Convert the custom bottom-up wall grid to a standard Nav2 PGM/YAML map."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import yaml


DIRECTIONS = ((0, 1, 1, 4), (1, 0, 2, 8), (0, -1, 4, 1), (-1, 0, 8, 2))


@dataclass(frozen=True)
class Maze:
    grid: int
    cell_size: float
    origin: tuple
    start: tuple
    cells: tuple
    destinations: dict

    def cell_center(self, cell):
        return tuple(self.origin[i] + (cell[i] + .5) * self.cell_size for i in (0, 1))

    def wall_segments(self):
        edges = set()
        for y, row in enumerate(self.cells):
            for x, walls in enumerate(row):
                if walls & 1:
                    edges.add(((x, y + 1), (x + 1, y + 1)))
                if walls & 2:
                    edges.add(((x + 1, y), (x + 1, y + 1)))
                if walls & 4:
                    edges.add(((x, y), (x + 1, y)))
                if walls & 8:
                    edges.add(((x, y), (x, y + 1)))
        return tuple(tuple(tuple(self.origin[i] + p[i] * self.cell_size
                                 for i in (0, 1)) for p in edge)
                     for edge in sorted(edges))


def load_maze(path):
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('The maze must be a YAML mapping')
    grid = data.get('grid')
    if type(grid) is not int or grid <= 0:
        raise ValueError('grid must be a positive integer')
    size = float(data.get('cell_size_m', 0))
    if not math.isfinite(size) or size <= 0:
        raise ValueError('cell_size_m must be positive and finite')
    origin = data.get('origin', [0., 0.])
    if not isinstance(origin, (list, tuple)) or len(origin) != 2:
        raise ValueError('origin must contain [x, y]')
    origin = tuple(float(v) for v in origin)
    if not all(math.isfinite(v) for v in origin):
        raise ValueError('origin must be finite')
    if data.get('walls_dir_bits') != {'N': 1, 'E': 2, 'S': 4, 'W': 8}:
        raise ValueError('Expected wall bits N=1, E=2, S=4, W=8')
    cells = data.get('cells')
    if (not isinstance(cells, list) or len(cells) != grid or
            any(not isinstance(row, list) or len(row) != grid for row in cells)):
        raise ValueError('cells must have grid rows and grid columns')
    if any(type(v) is not int or not 0 <= v <= 15 for row in cells for v in row):
        raise ValueError('Wall masks must be integers from 0 to 15')
    for y in range(grid):
        for x in range(grid):
            for dx, dy, bit, opposite in DIRECTIONS:
                nx, ny = x + dx, y + dy
                if 0 <= nx < grid and 0 <= ny < grid:
                    if bool(cells[y][x] & bit) != bool(cells[ny][nx] & opposite):
                        raise ValueError(f'Inconsistent shared wall: {(x, y)} / {(nx, ny)}')
                elif not cells[y][x] & bit:
                    raise ValueError(f'Open outside boundary at {(x, y)}')

    def coordinate(value):
        if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                any(type(v) is not int or not 0 <= v < grid for v in value)):
            raise ValueError(f'Invalid maze cell: {value}')
        return tuple(value)

    destinations = data.get('destinations', {})
    if not isinstance(destinations, dict):
        raise ValueError('destinations must be a mapping')
    return Maze(grid, size, origin, coordinate(data.get('start')),
                tuple(tuple(row) for row in cells),
                {name: coordinate(cell) for name, cell in destinations.items()})


def rasterize(maze, resolution=.025, wall_thickness=.05):
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError('resolution must be positive and finite')
    if not math.isfinite(wall_thickness) or not resolution <= wall_thickness < maze.cell_size:
        raise ValueError('wall_thickness must be at least resolution and smaller than a cell')
    pixels_per_cell = maze.cell_size / resolution
    if not math.isclose(pixels_per_cell, round(pixels_per_cell), abs_tol=1e-8):
        raise ValueError('cell_size_m must be an integer multiple of resolution')
    width = maze.grid * round(pixels_per_cell)
    pixels = bytearray([255]) * (width * width)  # Rows increase northwards.
    half = wall_thickness / 2
    for first, second in maze.wall_segments():
        bounds = []
        for axis in (0, 1):
            low = (min(first[axis], second[axis]) - maze.origin[axis] - half) / resolution
            high = (max(first[axis], second[axis]) - maze.origin[axis] + half) / resolution
            bounds.append((max(0, math.ceil(low - .5 - 1e-8)),
                           min(width - 1, math.floor(high - .5 + 1e-8))))
        (x0, x1), (y0, y1) = bounds
        for y in range(y0, y1 + 1):
            pixels[y * width + x0:y * width + x1 + 1] = bytes(x1 - x0 + 1)
    return width, pixels


def export_map(source, output_dir, resolution=.025, wall_thickness=.05):
    maze = load_maze(source)
    width, pixels = rasterize(maze, resolution, wall_thickness)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # PGM row 0 is the north edge; OccupancyGrid row 0 is the south edge.
    with (directory / 'maze.pgm').open('wb') as stream:
        stream.write(f'P5\n{width} {width}\n255\n'.encode('ascii'))
        for y in reversed(range(width)):
            stream.write(pixels[y * width:(y + 1) * width])
    metadata = dict(image='maze.pgm', mode='trinary', resolution=resolution,
                    origin=[*maze.origin, 0.], negate=0,
                    occupied_thresh=.65, free_thresh=.196)
    output = directory / 'maze.yaml'
    output.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--resolution', default=.025, type=float)
    parser.add_argument('--wall-thickness', default=.05, type=float)
    args = parser.parse_args()
    try:
        output = export_map(args.input, args.output_dir, args.resolution, args.wall_thickness)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f'ROS map: {output}')
