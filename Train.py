from ConnectFourEnvironment import ConnectFourEnvironment
from Agent import Agent
from Main import auto_move
import os

# Builds a snapshot folder if one doesn't already exist
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def main(iterations, eval_every, save_every):
    env = ConnectFourEnvironment(render_mode=None)
    agent = Agent(player=1)
    #agent.load(os.path.join(CHECKPOINT_DIR, f"{500}.weights.h5"))
    agent.epsilon = 0.5
    agent.epsilon_decay = 0.99998
    for iteration in range(iterations):
        #iteration += 500
        iterate(agent, env)

        # Evaluate the model's winrate
        if iteration % eval_every == 0:
            win_rate = evaluate(agent, env, eval_every)
            print(f"Iteration: {iteration} Epsilon: {agent.epsilon} Win Rate: {win_rate} ")

        # Save a snapshot of the model
        if iteration % save_every == 0:
            agent.model.save_weights(os.path.join(CHECKPOINT_DIR, f"{iteration}.weights.h5"))



def iterate(agent, env, train = True):
    board, _ = env.reset()
    done  = False
    pending = None
    while not done:
        player = env.current_player

        if player == 1:
            state = board
            action = agent.choose_action(board)
            next_board, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if done:
                if train:
                    agent.remember(state, action, reward, next_board, True)
            else:
                pending = (state, action)
        else:
            action = auto_move(env)
            next_board, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if pending is not None:
                p_state, p_action = pending
                if done:
                    r = -1.0 if info.get("winner") == 2 else 0.0
                    if train:
                        agent.remember(p_state, p_action, r, next_board, True)
                else: 
                    if train:
                        agent.remember(p_state, p_action, 0.0, next_board, False)
                pending = None
        
        board = next_board
        if train:
            agent.train()
    return info

def evaluate(agent, env, n_games):
    saved_eps = agent.epsilon
    agent.epsilon = 0.0
    wins = sum(1 for game in range(n_games) if iterate(agent, env, False).get("winner") == 1)
    agent.epsilon = saved_eps
    return wins / n_games


if __name__ == "__main__":
    main(10000, 100, 100)