import random
import numpy as np
from collections import deque
import tensorflow as tf

class EnergyAwareScheduler:
    """
    Implements an energy-aware task scheduler using Double DQN.

    GPU acceleration fixes applied:
    - Batch size increased to 256 (GPU needs large batches to be efficient)
    - Memory size increased to 10000 (larger buffer = better batch diversity)
    - replay() fully vectorized — no Python for-loop, all ops on GPU tensors
    - train_step compiled with @tf.function for XLA GPU acceleration
    - Target network hard-syncs every 100 steps (less overhead)
    """

    def __init__(self, state_size, action_size, memory_size=10000, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995,
                 learning_rate=0.001, tau=0.01, target_update_freq=100):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=memory_size)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.learning_rate = learning_rate
        self.tau = tau
        self.target_update_freq = target_update_freq
        self.replay_counter = 0

        # Double DQN: online model + target model
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.target_model.set_weights(self.model.get_weights())

        # Compile train step with tf.function for GPU XLA acceleration
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=self.learning_rate)
        self._train_step = tf.function(self._train_step_inner, reduce_retracing=True)

    def _build_model(self):
        """
        Neural network for Q-value estimation.
        Architecture: Input(45) -> Dense(128, ReLU) -> Dense(64, ReLU) -> Output(10)
        """
        inputs  = tf.keras.Input(shape=(self.state_size,))
        x       = tf.keras.layers.Dense(128, activation='relu')(inputs)
        x       = tf.keras.layers.Dense(64,  activation='relu')(x)
        outputs = tf.keras.layers.Dense(self.action_size, activation='linear')(x)
        model   = tf.keras.Model(inputs=inputs, outputs=outputs)
        return model

    def _train_step_inner(self, states, targets):
        """Single GPU-accelerated training step using GradientTape."""
        with tf.GradientTape() as tape:
            predictions = self.model(states, training=True)
            loss = tf.reduce_mean(tf.square(targets - predictions))
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return loss

    def update_target_network(self):
        """Hard-copy online model weights into the target network."""
        self.target_model.set_weights(self.model.get_weights())

    def remember(self, state, action, reward, next_state, done, delta_Q):
        """Store a transition in replay memory."""
        self.memory.append((state, action, reward, next_state, done, delta_Q))

    def predict(self, state):
        """Predict Q-values for a given state using the online model."""
        state_tensor = tf.convert_to_tensor(state.reshape(1, -1), dtype=tf.float32)
        return self.model(state_tensor, training=False)

    def act(self, state):
        """
        Choose an action using epsilon-greedy policy.
        - With probability epsilon: random action (exploration)
        - Otherwise: action with highest Q-value from online model (exploitation)
        """
        if random.random() <= self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = tf.convert_to_tensor(state.reshape(1, -1), dtype=tf.float32)
        act_values = self.model(state_tensor, training=False)
        return int(tf.argmax(act_values, axis=1).numpy()[0])

    def replay(self, batch_size):
        """
        Fully vectorized Double DQN training step.
        No Python for-loop — all operations run as GPU tensor ops.
        """
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)

        # Stack into GPU tensors in one shot
        states      = tf.constant(np.array([i[0] for i in minibatch]), dtype=tf.float32)
        actions     = np.array([i[1] for i in minibatch], dtype=np.int32)
        rewards     = tf.constant(np.array([i[2] for i in minibatch]), dtype=tf.float32)
        next_states = tf.constant(np.array([i[3] for i in minibatch]), dtype=tf.float32)
        dones       = tf.constant(np.array([i[4] for i in minibatch]), dtype=tf.float32)
        deltas      = tf.constant(np.array([i[5] for i in minibatch]), dtype=tf.float32)

        # --- Vectorized Double DQN target computation ---
        # Online model selects best next action
        next_q_online  = self.model(next_states, training=False)          # (B, actions)
        next_actions   = tf.argmax(next_q_online, axis=1, output_type=tf.int32)  # (B,)

        # Target model evaluates that action
        next_q_target  = self.target_model(next_states, training=False)   # (B, actions)

        # Gather target Q-values for selected actions — fully vectorized
        batch_idx      = tf.range(batch_size, dtype=tf.int32)
        gather_idx     = tf.stack([batch_idx, next_actions], axis=1)      # (B, 2)
        next_q_values  = tf.gather_nd(next_q_target, gather_idx)          # (B,)

        # Bellman target: r + γ * Q_target(s', a*) * (1 - done) + delta
        td_targets     = rewards + self.gamma * next_q_values * (1.0 - dones) + deltas  # (B,)

        # Build full target matrix — only update the taken action's Q-value
        current_q      = self.model(states, training=False)               # (B, actions)
        action_idx     = tf.stack([batch_idx, actions], axis=1)           # (B, 2)
        targets        = tf.tensor_scatter_nd_update(current_q, action_idx, td_targets)

        # GPU-accelerated training step
        self._train_step(states, targets)

        # Periodically sync target network
        self.replay_counter += 1
        if self.replay_counter % self.target_update_freq == 0:
            self.update_target_network()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay