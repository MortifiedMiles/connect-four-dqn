import numpy as np
import tensorflow as tf
import random
from collections import deque

class Agent():

    def __init__(self, player):
        self.player = player
        self.epsilon = 1
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.999
        self.gamma = 1
        self.batch_size = 50
        self.memory = deque(maxlen = 10000)
        self.model = self.build_model()
        self.target_model = self.build_model()
        self.target_update_freq = 100
        self.training_steps = 0

    def build_model(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape = (6,7)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(100, 'relu'),
            tf.keras.layers.Dense(100, 'relu'),
            tf.keras.layers.Dense(7, 'linear')
        ])
        model.compile(tf.keras.optimizers.Adam(0.001), 'mse')
        return model

    def encode_state(self, board):
        state = np.zeros((6, 7), np.float32)
        state[board == self.player] = 1
        state[board == (3 - self.player)] = -1
        return state

    def update_target_network(self):
        self.target_model.set_weights(self.model.get_weights())

    def get_legal_actions(self, board):
        legal_actions = []
        for col in range(7):
            if board[0][col] == 0:
                legal_actions.append(col)
        return legal_actions

    def get_action_mask(self, board):
        action_mask = []
        for col in range(7):
            if board[0][col] == 0:
                action_mask.append(True)
            else:
                action_mask.append(False)
        return action_mask

    def choose_action(self, board):
        if random.random() < self.epsilon:
            return random.choice(self.get_legal_actions(board))
        state = np.expand_dims(board, 0)
        q_values = self.model.predict(state, verbose = 0)[0]
        action_mask = self.get_action_mask(board)
        for col in range(7):
            if action_mask[col] is False:
                q_values[col] = -np.inf
        return np.argmax(q_values)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train(self):
        if len(self.memory) < self.batch_size:
            return
        batches = random.sample(self.memory, self.batch_size)
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        for state, action, reward, next_state, done in batches:
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            dones.append(done)
        states = np.array(states)
        next_states = np.array(next_states)
        current_q_vals = self.model.predict(states, verbose = 0)
        future_q_vals = self.target_model.predict(next_states, verbose = 0)
        target_q_vals = []
        target_q_val = None
        for index in range(self.batch_size):
            if dones[index] is True:
                target_q_vals.append(rewards[index])
            else:
                target_q_val = rewards[index] + self.gamma * max(future_q_vals[index])
                target_q_vals.append(target_q_val)
        current_q_vals_c = current_q_vals.copy()
        for index in range(self.batch_size):
            current_q_vals_c[index][actions[index]] = target_q_vals[index]
        self.model.fit(states, current_q_vals_c, batch_size=self.batch_size, epochs=1, verbose=0)
        self.training_steps += 1
        if self.training_steps == self.target_update_freq:
            self.update_target_network()
            self.target_update_freq *= 2
        self.decay_epsilon()

    def decay_epsilon(self):
        if self.epsilon <= self.epsilon_min:
            self.epsilon = self.epsilon_min
        else:
            self.epsilon = self.epsilon * self.epsilon_decay

    def save(self, file_name):
        self.model.save_weights(file_name)

    def load(self, file_name):
        self.model.optimizer.build(self.model.trainable_variables)
        self.model.load_weights(file_name)