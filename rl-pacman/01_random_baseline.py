"""
01 - 随机策略 Baseline
======================
目的：熟悉Gym环境接口，建立性能基准

CartPole环境：
- 状态：[车位置, 车速度, 杆角度, 杆角速度] (4维连续)
- 动作：0=左推, 1=右推 (离散)
- 奖励：每存活一步 +1
- 终止：杆倒下(>12°)或车出界
- 目标：尽可能长时间保持平衡 (最高500步)
"""

import gymnasium as gym
import numpy as np


def random_policy(state):
    """随机策略：完全随机选择动作"""
    return np.random.randint(0, 2)  # 0 或 1


def run_episode(env, policy):
    """运行一个完整的episode"""
    state, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = policy(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated

    return total_reward


def evaluate(env, policy, n_episodes=100):
    """评估策略的平均表现"""
    rewards = [run_episode(env, policy) for _ in range(n_episodes)]
    return np.mean(rewards), np.std(rewards)


if __name__ == "__main__":
    env = gym.make("CartPole-v1")

    mean_reward, std_reward = evaluate(env, random_policy)
    print(f"随机策略: {mean_reward:.1f} ± {std_reward:.1f} (目标: 500)")

    # Gym核心循环演示
    print("\n--- Gym 核心接口 ---")
    state, info = env.reset()  # 重置环境，获取初始状态
    print(f"初始状态: {state}")

    action = env.action_space.sample()  # 从动作空间随机采样
    next_state, reward, terminated, truncated, info = env.step(action)
    print(f"执行动作 {action} -> 新状态: {next_state}, 奖励: {reward}")

    env.close()
