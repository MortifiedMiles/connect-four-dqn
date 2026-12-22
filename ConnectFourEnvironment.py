import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame

ROWS, COLS = 6, 7
SQ = 100 # cell pizel size
RADIUS = SQ // 2 - 8
COLORS = {
    "board": (0, 0, 255),
    "empty": (255, 255, 255),
    "label": (150, 150, 150),
    "win": (20, 20, 20),
    1: (255, 0, 0), # player 1
    2: (255, 255, 0), # player 2
}

def check_if_win(board, player):
        b = board == player
        if (b[:, :-3] & b[:, 1:-2] & b[:, 2:-1] & b[:, 3:]).any():  # Horizontal
            return True
        if (b[:-3, :] & b[1:-2, :] & b[2:-1, :] & b[3:, :]).any():  # Vertical
            return True
        if (b[:-3, :-3] & b[1:-2, 1:-2] & b[2:-1, 2:-1] & b[3:, 3:]).any():  # Diagonal \
            return True
        if (b[3:, :-3] & b[2:-1, 1:-2] & b[1:-2, 2:-1] & b[:-3, 3:]).any():  # Diagonal /
            return True
        return False

def drop_row(board, col):
    open_rows = np.flatnonzero(board[:, col] == 0)
    return int(np.max(open_rows)) if open_rows.size > 0 else None

def would_win(board, player, col):
    row = drop_row(board, col)
    if row is None:
        return False
    test = board.copy()
    test[row, col] = player
    return check_if_win(test, player)

class ConnectFourEnvironment(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode = None):
        super().__init__()
        self.move_options = spaces.Discrete(COLS)
        self.box = spaces.Box(0, 2, (ROWS,COLS), np.int8)
        self.render_mode = render_mode
        self.current_player = 1
        self.reset()
        self.last_move = None
        self._screen = None
        self._pg = None
        self.hover_col = None
        self.banner = None

    def reset(self, seed = None, options = None):
        super().reset(seed = seed)
        self.board = np.zeros((ROWS,COLS), np.int8)
        self.current_player = 1
        self.last_move = None
        return self.board.copy(), {}
        # Row 0 is the top row, Row 5 is the bottom row
    
    def check_if_win(self, player):
        return check_if_win(self.board, player)

    def step(self, move):
        move = int(move)
        if not self.valid_move(move):
            return self.board.copy(), -10.0, True, False, {'invalid_move' : True}
        mover = self.current_player
        self.make_move(move)
        if self.check_if_win(mover):
            return self.board.copy(), 1.0, True, False, {'winner' : mover}
        if np.all(self.board != 0):
            return self.board.copy(), 0.0, True, False, {'result' : 'Tie'}
        if mover == 1:
            self.current_player = 2
        else:
            self.current_player = 1
        return self.board.copy(), 0.0, False, False, {}
        
    def valid_move(self, move):
        return bool(0 <= move < COLS and self.board[0, move] == 0)
    
    def legal_moves(self):
        return  np.flatnonzero(self.board[0] == 0)

    def make_move(self, move):
        row = int(np.max(np.flatnonzero(self.board[:, move] == 0)))
        self.board[row, move] = self.current_player
        self.last_move = (row, move)
        return row, move
    
    def render(self):
        if self.render_mode is None:
            return None
        if self._screen is None:
            self._init_pygame()
        self._draw_board()
        if self.render_mode == "human":
            self._pg.event.pump()
            self._pg.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None
        return np.transpose(self._pg.surfarray.array3d(self._screen), axes=(1, 0, 2))
    
    def close(self):
        if self._screen is not None:
            if self.render_mode == "human":
                self._pg.display.quit()
            self._pg.font.quit()
            self._screen = None

    def winning_cells(self):
        for p in (1, 2):
            b = self.board == p
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                for r in range(ROWS):
                    for c in range(COLS):
                        if all(0 <= r + i * dr < ROWS and 0 <= c + i * dc < COLS and b[r + i * dr, c + i * dc] for i in range(4)):
                            return [(r + i * dr, c + i * dc) for i in range(4)]
        return []


    def _init_pygame(self):
        self._pg = pygame
        self._size = (COLS * SQ, (ROWS + 1) * SQ)
        pygame.font.init()
        if self.render_mode == "human":
            self._pg.display.init()
            pygame.display.set_caption("Connect Four")
            self._screen = self._pg.display.set_mode((self._size))
        else:
            self._screen = self._pg.Surface((self._size))
        pygame.font.init()
        self._clock = self._pg.time.Clock()
        self._big_font = self._pg.font.SysFont("Arial", 48)
        self._font = self._pg.font.SysFont("Arial", 24)

    def _draw_board(self):
        pg, s = self._pg, self._screen
        s.fill(COLORS["empty"])
        win = self.winning_cells()
        for r in range(ROWS):
            for c in range(COLS):
                x, y = c * SQ, (r + 1) * SQ
                pg.draw.rect(s, COLORS["board"], (x, y, SQ, SQ))
                center = (x + SQ // 2, y + SQ // 2)
                v = int(self.board[r, c])
                pg.draw.circle(s, COLORS["empty"] if v == 0 else COLORS[v], center, RADIUS)
                if (r, c) in win:
                    pg.draw.circle(s, COLORS["win"], center, RADIUS, 5)
        for c in range(COLS):
            label = self._font.render(str(c), True, COLORS["label"])
            s.blit(label, (c * SQ + SQ // 2 - label.get_width() // 2, 5))
        if self.last_move is not None:
            r, c = self.last_move
            pg.draw.circle(s, COLORS[int(self.board[r, c])], (c * SQ + SQ // 2, SQ - 14), 8)
        
        if self.hover_col is not None and self.valid_move(self.hover_col):
            pg.draw.rect(s, COLORS[self.current_player], (self.hover_col * SQ, 0, SQ, SQ), 5)

        if self.banner is not None:
            text = self._big_font.render(self.banner, True, COLORS["label"])
            w, h = text.get_size()
            box = pg.Rect(0, 0, w + 20, h + 20)
            box.center = (self._size[0] // 2, self._size[1] // 2)
            pg.draw.rect(s, COLORS["board"], box)
            s.blit(text, (box.x + 10, box.y + 10))
    


                    
            