"""每个动作均绘制一帧；暂停期间继续处理窗口事件。"""

import os
from collections import Counter
from types import SimpleNamespace

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

import draw_map as drawing
from task import ACTION_NAMES, DELIVERED, DIRECTIONS, Episode, ViewerClosed


class PathViewer:
    def __init__(self, task, optimal_steps, speed=60):
        pygame.display.init()
        pygame.font.init()
        pygame.key.stop_text_input()
        self.screen = pygame.display.set_mode((drawing.WIDTH + 350, drawing.HEIGHT))
        pygame.display.set_caption("RobotWork - RL Exploration / Optimal Path")
        self.background = drawing.draw_map(pygame)
        font_names = "notosanscjksc,microsoftyahei,simhei,notosanscjk"
        self.font = pygame.font.SysFont(font_names, 17)
        self.small_font = pygame.font.SysFont(font_names, 15)
        self.clock = pygame.time.Clock()
        self.task = task
        self.optimal_steps = optimal_steps
        self.speed = speed
        self.paused = False
        self.single_step = False
        self.best_steps = None
        self.history = []
        self.training_episode = 0
        self.training_actions = 0
        self.training_budget = 0
        self.replaying = False
        self.replay_length = 0
        self.testing = False
        self.test_summary = {}
        self.mode = "强化学习：逐动作探索"
        self.closed = False

    def _events(self):
        commands = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise ViewerClosed()
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                raise ViewerClosed()
            if event.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif event.key == pygame.K_n:
                self.paused = True
                self.single_step = True
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS,
                               pygame.K_UP):
                self.speed = min(240, max(self.speed + 1, round(self.speed * 1.5)))
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS, pygame.K_DOWN):
                self.speed = max(1, round(self.speed / 1.5))
            elif event.key in (pygame.K_o, pygame.K_b, pygame.K_r):
                commands.append(event.key)
        return commands

    def _text(self, text, x, y, color=(38, 38, 38), small=False):
        font = self.small_font if small else self.font
        self.screen.blit(font.render(str(text), True, color), (x, y))

    def _panel_rows(self, session, episode=None, epsilon=None, total=None):
        state = session.state
        if state.complete:
            status = "已完成：达到最优" if session.steps == self.optimal_steps else "已完成：成功投放"
        elif session.ended:
            status = "已结束：达到动作上限"
        else:
            status = "已暂停" if self.paused else ("正在回放" if self.replaying else "正在训练")
        if self.testing:
            if session.ended:
                status = "本轮成功，将继续测试" if state.complete else "本轮超时，将继续测试"
            else:
                status = "测试已暂停" if self.paused else "模型循环测试中"
        elif not self.replaying:
            if self.training_budget and self.training_actions >= self.training_budget:
                status = "训练预算已完成"
            elif self.best_steps == self.optimal_steps:
                status = "已找到最优，已暂停" if self.paused else "已找到最优，继续学习"
            elif state.complete:
                status = "本回合完成，继续学习"
        if self.testing:
            progress = f"测试轮次：{episode or 0}   总动作：{total or 0}"
        elif self.replaying:
            progress = f"回放进度：{len(session.actions)}/{self.replay_length} 动作"
        else:
            actions = self.training_actions if total is None else total
            budget = f"/{self.training_budget}" if self.training_budget else ""
            progress = f"回合：{episode or self.training_episode}  训练：{actions}{budget}"
        action = ACTION_NAMES[session.last_action] if session.last_action is not None else "路径开始"
        rows = [self.mode, status, progress,
                f"速度：{self.speed} 动作/秒",
                f"起点：屈原{self.task.balls[0]}  王昭君{self.task.balls[1]}",
                f"位置：{state.position}  朝向：{'上右下左'[state.direction]}",
                f"携带：{drawing.COLOR_NAMES.get(state.carrying, '无')}  已送达：{sum(s == DELIVERED for s in state.statuses)}/2",
                f"Step：{session.steps}  动作：{action}" + ("（撞墙）" if session.events == ["collision"] else "")]
        if self.testing:
            summary = self.test_summary
            completed = summary.get('completed_rounds', 0)
            successes = summary.get('successes', 0)
            rows.extend([
                f"完成：{completed} 成功：{successes} 失败：{completed-successes}",
                f"成功率：{summary.get('success_rate', 0):.1%}"])
        else:
            best = self.best_steps if self.best_steps is not None else '暂无'
            rows.append(f"最优 Step：{self.optimal_steps}  最佳：{best}")
        return rows

    def draw(self, session, episode=None, epsilon=None, total=None):
        self.screen.fill((245, 247, 250))
        self.screen.blit(self.background, (0, 0))
        overlay = pygame.Surface(self.background.get_size(), pygame.SRCALPHA)
        visits = Counter(position for position, _, _ in session.path)
        for (x, y), count in visits.items():
            sx, sy = drawing.grid_point(x, y + 1)
            pygame.draw.rect(overlay, (255, 170, 30, min(125, 15 + count * 10)),
                             (sx + 4, sy + 4, drawing.CELL_SIZE - 8,
                              drawing.CELL_SIZE - 8))
        self.screen.blit(overlay, (0, 0))
        palette = {None: (20, 170, 100), "blue": drawing.BLUE, "red": drawing.RED}
        for before, after in zip(session.path, session.path[1:]):
            a, carrying, _ = before
            b, _, _ = after
            if a != b:
                start = drawing.grid_point(a[0] + .5, a[1] + .5)
                end = drawing.grid_point(b[0] + .5, b[1] + .5)
                pygame.draw.line(self.screen, palette[carrying], start, end, 4)
        state = session.state
        positions = [p if status == 0 else None
                     for p, status in zip(self.task.balls, state.statuses)]
        drawing.draw_markers(pygame, self.screen, *positions,
                             delivered=tuple(status == DELIVERED for status in state.statuses))
        drawing.draw_player(pygame, self.screen, SimpleNamespace(
            position=state.position, direction=DIRECTIONS[state.direction],
            carrying=state.carrying))
        self._text("绿色：空手  蓝线：携屈原  红线：携王昭君  橙色：访问次数", 48,
                   drawing.HEIGHT - 48, small=True)
        self._text("分别送达“楚”“汉”；接取与送达自动完成；新回合清空轨迹", 48,
                   drawing.HEIGHT - 25, small=True)
        x = drawing.WIDTH + 15
        rows = self._panel_rows(session, episode, epsilon, total)
        for i, row in enumerate(rows):
            self._text(row, x, 16 + i * 26)
        y = 16 + len(rows) * 26 + 24
        controls = ["Space：暂停/继续  N：单步", "+/- 或 ↑/↓：调速  Esc：退出"]
        if self.replaying:
            controls += ["O：最优路径  B：学习路径", "R：重新回放"]
        for line in controls:
            self._text(line, x, y, small=True)
            y += 23
        pygame.display.flip()

    def show(self, env):
        self.training_episode = env.episode_number
        self.training_actions = env.training_steps
        self.replaying = False
        self.testing = False
        self._display_environment(env)

    def show_test(self, env):
        self.testing = True
        self.replaying = False
        self._display_environment(env)

    def _display_environment(self, env):
        self.draw(env.session, env.episode_number, env.epsilon, env.training_steps)
        self._events()
        while self.paused and not self.single_step:
            self.draw(env.session, env.episode_number, env.epsilon, env.training_steps)
            self._events()
            self.clock.tick(30)
        self.single_step = False
        self.clock.tick(self.speed)

    def _begin_replay(self, chosen):
        self.mode = chosen[0]
        self.replaying = True
        self.testing = False
        self.replay_length = len(chosen[1])
        return Episode(self.task, max(1, self.replay_length))

    def replay(self, optimal, best=None, start_best=False):
        """完成后保留窗口；O/B 切换两种来源，R 重新逐步播放。"""
        chosen = best if start_best and best is not None else optimal
        session = self._begin_replay(chosen)
        self.paused = False
        while True:
            self.mode = chosen[0]
            self.draw(session)
            commands = self._events()
            replacement = None
            if pygame.K_o in commands:
                replacement = optimal
            elif pygame.K_b in commands and best is not None:
                replacement = best
            elif pygame.K_r in commands:
                replacement = chosen
            if replacement:
                chosen = replacement
                session = self._begin_replay(chosen)
                self.single_step = False
                continue
            if (not self.paused or self.single_step) and not session.ended:
                session.advance(chosen[1][len(session.actions)])
                self.single_step = False
            self.clock.tick(self.speed if not session.ended else 30)

    def close(self):
        self.closed = True
        pygame.quit()
