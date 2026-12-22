import numpy as np
import pygame
from ConnectFourEnvironment import ConnectFourEnvironment, would_win, SQ, COLS
from Agent import Agent
import os

TRAIN_COUNT = 0

# Builds a snapshot folder if one doesn't already exist
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def main(delay = 50, render_mode = "human", player_1 = "auto", player_2 = "auto", model_weights_1 = None, model_weights_2 = None):
    env = ConnectFourEnvironment(render_mode)
    if player_1 == "agent":
        agent_1 = Agent(1)
        agent_1.load(os.path.join(CHECKPOINT_DIR, f"{2000}.weights.h5"))
    else:
        None
    if player_2 == "agent":
        agent_2 = Agent(2)
        agent_2.load(os.path.join(CHECKPOINT_DIR, f"{100}.weights.h5"))
    else:
        None    
    auto = False
    if player_1 != "human" and player_2 != "human":
        auto = True
    if env.render_mode == "human":
        env.metadata["render_fps"] = 60
    else:
        env.metadata["render_fps"] = 4
    obs, _ = env.reset()
    done = False # game finished
    running = True # game running
    while running:
        # Handle automatic moves for player 1 and player 2
        if player_1 == "auto" and not done and env.current_player == 1:
            pygame.time.delay(int(delay * 10))
            done = drop(env, auto_move(env))
        elif player_2 == "auto" and not done and env.current_player == 2:
            pygame.time.delay(int(delay * 10))
            done = drop(env, auto_move(env))


        # Handle agent moves for player 1 and player 2
        if player_1 == "agent" and not done and env.current_player == 1:
            pygame.time.delay(int(delay * 10))
            done = drop(env, agent_1.choose_action(env.board))
        elif player_2 == "agent" and not done and env.current_player == 2:
            pygame.time.delay(int(delay * 10))
            done = drop(env, agent_2.choose_action(env.board))

        if player_1 == "agent" or player_2 == "agent":
            global TRAIN_COUNT
            TRAIN_COUNT += 1

        # Event handler
        for event in pygame.event.get() if env._screen else []:
            #print(f"Event: {event}")  # Debugging line to print the event
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()
                    done = False
                    env.hover_col = None
            
            # Handle mouse motion and mouse click(human moves) for player 1 and player 2
            elif event.type == pygame.MOUSEMOTION:
                col = event.pos[0] // SQ
                env.hover_col = None if (auto or done or not 0 <= col < COLS) else col
            elif event.type == pygame.MOUSEBUTTONDOWN and not auto and not done:
                col = event.pos[0] // SQ
                if 0 <= col and env.valid_move(col):
                    done = drop(env, col)

        # Render the environment if it's still running
        if running:
            env.render()
    env.close()

def drop(env, col):
    mover = env.current_player
    obs, reward, terminated, truncated, info = env.step(col)
    if terminated:
        env.banner = f"Player {mover} wins!" if "winner" in info else "It's a tie!"
    #else:
        #env.banner = f"Player {env.current_player}'s turn"
    return terminated or truncated

def auto_move(env):
    for col in range(COLS):
        if would_win(env.board, env.current_player, col):
            # Check if the current player can win in the next move
            return col
        else:
            if would_win(env.board, 3 - env.current_player, col):
                # Check if the opponent can win in the next move and block it
                return col
    # If no winning or blocking move is found, choose a random legal move
    return np.random.choice(env.legal_moves())

if __name__ == "__main__":
    main(50, "human", "agent", "agent")