"""
02 - Q-Learning (表格法)
========================
核心思想：学习一个Q表 Q(s,a) = 在状态s采取动作a的期望累计奖励

Q值更新公式 (Bellman方程):
    Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s',a') - Q(s,a)]

其中：
    α (learning_rate): 学习率，控制更新步长
    γ (gamma): 折扣因子，权衡即时奖励vs未来奖励
    r: 即时奖励
    max Q(s',a'): 下一状态的最大Q值（贪心估计）

探索vs利用 (ε-greedy):
    - 以概率 ε 随机探索
    - 以概率 1-ε 选择当前最优动作
"""

import gymnasium as gym
import numpy as np
from collections import defaultdict


class QLearningAgent:
    def __init__(
        self,
        n_actions,
        learning_rate=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
    ):
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Q表：默认值为0
        self.q_table = defaultdict(lambda: np.zeros(n_actions))

    def discretize_state(self, state):
        """将连续状态离散化（CartPole专用）"""
        # 定义每个维度的区间
        bins = [
            np.linspace(-4.8, 4.8, 10),    # 车位置
            np.linspace(-4, 4, 10),         # 车速度
            np.linspace(-0.418, 0.418, 10), # 杆角度
            np.linspace(-4, 4, 10),         # 杆角速度
        ]
        discrete = tuple(
            np.digitize(state[i], bins[i]) for i in range(len(state))
        )
        return discrete

    def choose_action(self, state):
        """ε-greedy策略选择动作"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)  # 探索
        else:
            return np.argmax(self.q_table[state])  # 利用

    def learn(self, state, action, reward, next_state, done):
        """Q-Learning更新"""
        current_q = self.q_table[state][action]

        if done:
            target = reward  # 终止状态没有未来奖励
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])

        # Q值更新
        self.q_table[state][action] += self.lr * (target - current_q)

    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train(env, agent, n_episodes=1000):
    """训练循环"""
    rewards_history = []

    for episode in range(n_episodes):
        state, _ = env.reset()
        state = agent.discretize_state(state)
        total_reward = 0
        done = False

        while not done:
            action = agent.choose_action(state)
            next_state_raw, reward, terminated, truncated, _ = env.step(action)
            next_state = agent.discretize_state(next_state_raw)
            done = terminated or truncated

            # 学习
            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        rewards_history.append(total_reward)

        if (episode + 1) % 100 == 0:
            avg = np.mean(rewards_history[-100:])
            print(f"Episode {episode+1}, 平均奖励: {avg:.1f}, ε: {agent.epsilon:.3f}")

    return rewards_history


if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    agent = QLearningAgent(n_actions=2)

    print("开始训练 Q-Learning...")
    rewards = train(env, agent, n_episodes=1000)

    # 测试训练好的策略
    print("\n--- 测试 ---")
    agent.epsilon = 0  # 关闭探索
    test_rewards = []
    for _ in range(100):
        state, _ = env.reset()
        state = agent.discretize_state(state)
        total = 0
        done = False
        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = agent.discretize_state(next_state)
            total += reward
            done = terminated or truncated
        test_rewards.append(total)

    print(f"测试结果: {np.mean(test_rewards):.1f} ± {np.std(test_rewards):.1f}")
    print(f"Q表大小: {len(agent.q_table)} 个状态")

    env.close()
