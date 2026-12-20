"""用 pygame 复现参考图中的 16×16 地图。

安装依赖：python -m pip install -r requirements.txt
动态强化学习：python draw_map.py
启动后在控制台分别输入屈原、王昭君的起点坐标，回车使用默认位置。
角色由模型自动控制；Space 暂停，N 单步，+/- 调速，Esc 退出。
角色自动接取人物，并分别送达“楚”“汉”。

坐标以左下角为原点；墙体端点位于整数网格线上，格子编号为 0～15。
"""

from artwork import draw_cell, draw_icon


GRID_SIZE = 16
CELL_SIZE = 48
LEFT = 48
TOP = 20
WIDTH = LEFT + GRID_SIZE * CELL_SIZE + 24
HEIGHT = TOP + GRID_SIZE * CELL_SIZE + 98
BACKGROUND = (255, 255, 255)
WALL_COLOR = (38, 38, 38)
WALL_WIDTH = 6
DASH_COLOR = (105, 105, 105)
DASH_WIDTH = 2
DASH_LENGTH = 5
DASH_GAP = 7  # 周期为 12 像素，整除格宽，重叠线段的虚线位置一致。
BLUE = (0, 102, 255)
RED = (230, 40, 40)
PLAYER_COLOR = (0, 180, 80)
COLORS = {"blue": BLUE, "red": RED}
COLOR_NAMES = {"blue": "屈原", "red": "王昭君"}
TARGETS = {"blue": (7, 7), "red": (8, 8)}

# 水平线段：(y, 起始 x, 结束 x)，纵坐标自下向上增加。
HORIZONTAL_WALLS = (
    (15, 1, 3), (15, 8, 13),
    (14, 1, 2), (14, 4, 6), (14, 9, 11), (14, 12, 13), (14, 14, 16),
    (13, 1, 2), (13, 3, 7), (13, 12, 15),
    (12, 1, 5), (12, 6, 7), (12, 8, 9), (12, 12, 15),
    (11, 0, 3), (11, 14, 16),
    (10, 0, 2), (10, 3, 4), (10, 6, 11),
    (9, 2, 4), (9, 5, 7), (9, 8, 12), (9, 14, 16),
    (8, 2, 6), (8, 10, 15),
    (7, 0, 2), (7, 4, 5), (7, 7, 8), (7, 10, 14),
    (6, 7, 8), (6, 9, 10), (6, 11, 13),
    (5, 0, 1), (5, 4, 6), (5, 11, 13), (5, 14, 15),
    (4, 4, 6), (4, 9, 10), (4, 12, 15),
    (3, 1, 3), (3, 6, 7), (3, 9, 11),
    (2, 1, 3), (2, 5, 6),
    (1, 4, 5), (1, 6, 7), (1, 9, 11), (1, 12, 15),
)

# 垂直线段：(x, 起始 y, 结束 y)。
VERTICAL_WALLS = (
    (1, 14, 15), (1, 12, 13), (1, 8, 9), (1, 3, 5), (1, 0, 2),
    (2, 13, 14), (2, 8, 9),
    (3, 13, 15), (3, 5, 7), (3, 3, 4), (3, 1, 2),
    (4, 14, 15), (4, 10, 11), (4, 8, 9), (4, 1, 7),
    (5, 9, 13), (5, 7, 8), (5, 1, 2),
    (6, 10, 12), (6, 5, 8), (6, 3, 4), (6, 1, 2),
    (7, 14, 16), (7, 7, 9), (7, 5, 6), (7, 3, 4),
    (8, 13, 15), (8, 1, 6),
    (9, 12, 14), (9, 4, 9), (9, 1, 3),
    (10, 7, 8), (10, 4, 6),
    (11, 10, 13), (11, 1, 6),
    (12, 14, 15), (12, 9, 13), (12, 1, 3),
    (13, 14, 15), (13, 9, 11), (13, 5, 6),
    (14, 14, 16), (14, 9, 11), (14, 5, 7),
    (15, 12, 13), (15, 5, 8), (15, 1, 4),
)

HORIZONTAL_DASHES = (
    (14, 6, 7), (12, 7, 8), (11, 3, 4),
    (10, 2, 3), (7, 2, 3), (7, 8, 9), (1, 7, 8),
)
VERTICAL_DASHES = (
    (3, 4, 5), (3, 0, 1), (4, 15, 16),
    (7, 4, 5), (11, 13, 14), (12, 3, 4),
)


def grid_point(x, y):
    """将左下角原点的网格坐标转为 pygame 的屏幕坐标。"""
    return (round(LEFT + x * CELL_SIZE),
            round(TOP + (GRID_SIZE - y) * CELL_SIZE))


class Player:
    """从入口 (0, 0) 出发的角色，初始朝向地图上方。"""

    def __init__(self):
        self.position = (0, 0)
        self.direction = (0, 1)
        self.carrying = None

    def move(self, direction):
        """先转向，再尝试移动一格；实线墙和地图边界不可穿越。"""
        self.direction = direction
        x, y = self.position
        dx, dy = direction
        nx, ny = x + dx, y + dy
        if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
            return
        if dx:
            boundary = max(x, nx)
            blocked = any(wx == boundary and y1 <= y < y2
                          for wx, y1, y2 in VERTICAL_WALLS)
        else:
            boundary = max(y, ny)
            blocked = any(wy == boundary and x1 <= x < x2
                          for wy, x1, x2 in HORIZONTAL_WALLS)
        if not blocked:
            self.position = (nx, ny)


def draw_player(pygame, surface, player):
    """用线条绘制纸飞机形箭头，并让尖端朝向角色前方。"""
    x, y = player.position
    center = pygame.Vector2(grid_point(x + 0.5, y + 0.5))
    dx, dy = player.direction
    forward = pygame.Vector2(dx, -dy)
    right = pygame.Vector2(-forward.y, forward.x)

    def point(side, front):
        p = center + right * side + forward * front
        return round(p.x), round(p.y)

    outline = [point(0, 19), point(-17, -15),
               point(0, -7), point(17, -15)]
    color = COLORS[player.carrying] if player.carrying else PLAYER_COLOR
    if player.carrying:
        draw_icon(pygame, surface, "portrait", player.carrying, center, 26)
    pygame.draw.lines(surface, color, True, outline, 3)
    pygame.draw.line(surface, color, point(0, 14) if player.carrying else point(0, 0), point(0, 20), 3)


def dashed_line(pygame, surface, start, end):
    """所有网格和地图虚线共用同一种颜色、宽度、线长和间隔。"""
    start = pygame.Vector2(start)
    delta = pygame.Vector2(end) - start
    length = delta.length()
    if not length:
        return
    direction = delta / length
    offset = 0
    while offset < length:
        a = start + direction * offset
        b = start + direction * min(offset + DASH_LENGTH, length)
        pygame.draw.line(surface, DASH_COLOR, (round(a.x), round(a.y)),
                         (round(b.x), round(b.y)), DASH_WIDTH)
        offset += DASH_LENGTH + DASH_GAP


def read_coordinate(color_name, default=None):
    """读取一个格子坐标，格式或范围不正确时提示重新输入。"""
    while True:
        hint = f"，回车默认 {default[0]},{default[1]}" if default is not None else ""
        text = input(f"请输入{color_name}起点坐标（x,y，范围 0～15{hint}）：")
        if not text.strip() and default is not None:
            return default
        for separator in ",，()（）":
            text = text.replace(separator, " ")
        try:
            x, y = map(int, text.split())
        except ValueError:
            print("格式错误，请输入两个整数，例如 3,4 或 3 4。")
            continue
        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
            return x, y
        print("坐标超出地图范围，x 和 y 都必须在 0～15 之间。")


def draw_markers(pygame, surface, blue_position, red_position, delivered=(False, False)):
    """Draw portraits and destination plaques, including shared-cell layouts."""
    cells = {}
    for color, target in TARGETS.items():
        cells.setdefault(target, []).append(("destination", color))
    for color, position, arrived in zip(("blue", "red"), (blue_position, red_position), delivered):
        if arrived:
            position = TARGETS[color]
        if position is not None:
            cells.setdefault(tuple(position), []).append(("portrait", color))
    for (x, y), items in cells.items():
        draw_cell(pygame, surface, grid_point(x + 0.5, y + 0.5), items)


def draw_map(pygame):
    """返回用于窗口显示的完整地图 Surface，无需外部图片素材。"""
    surface = pygame.Surface((WIDTH, HEIGHT))
    surface.fill(BACKGROUND)

    # 先画统一样式的虚线网格，使粗墙体能覆盖网格交点。
    for i in range(1, GRID_SIZE):
        for start, end in ((grid_point(i, 0), grid_point(i, GRID_SIZE)),
                           (grid_point(0, i), grid_point(GRID_SIZE, i))):
            dashed_line(pygame, surface, start, end)

    for y, x1, x2 in HORIZONTAL_DASHES:
        dashed_line(pygame, surface, grid_point(x1, y), grid_point(x2, y))
    for x, y1, y2 in VERTICAL_DASHES:
        dashed_line(pygame, surface, grid_point(x, y1), grid_point(x, y2))

    for y, x1, x2 in HORIZONTAL_WALLS:
        pygame.draw.line(surface, WALL_COLOR, grid_point(x1, y),
                         grid_point(x2, y), WALL_WIDTH)
    for x, y1, y2 in VERTICAL_WALLS:
        pygame.draw.line(surface, WALL_COLOR, grid_point(x, y1),
                         grid_point(x, y2), WALL_WIDTH)

    # 四边外框。
    corners = [grid_point(0, 0), grid_point(16, 0),
               grid_point(16, 16), grid_point(0, 16)]
    pygame.draw.lines(surface, WALL_COLOR, True, corners, WALL_WIDTH)

    font = pygame.font.SysFont("Arial", 24)
    for i in range(GRID_SIZE):
        label = font.render(str(i), True, WALL_COLOR)
        surface.blit(label, label.get_rect(
            center=(grid_point(i + 0.5, 0)[0], TOP + GRID_SIZE * CELL_SIZE + 25)))
        surface.blit(label, label.get_rect(
            center=(25, grid_point(0, i + 0.5)[1])))

    return surface


def main():
    """启动动态强化学习、模型测试或最优路线展示。"""
    import sys
    from train import main as train_main
    from task import DEFAULT_BLUE, DEFAULT_RED
    args = sys.argv[1:]
    if not args:
        try:
            blue = read_coordinate("屈原", DEFAULT_BLUE)
            red = read_coordinate("王昭君", DEFAULT_RED)
        except (EOFError, KeyboardInterrupt):
            return
        args = ["--blue", *map(str, blue), "--red", *map(str, red)]
    train_main(args)


if __name__ == "__main__":
    main()
