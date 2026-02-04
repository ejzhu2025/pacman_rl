"""
05 - 随机策略可视化
==================
用随机策略跑CartPole，对比DQN的效果
"""

import gymnasium as gym
import numpy as np
import time


def visualize_random(n_episodes=5):
    """随机策略可视化"""
    env = gym.make("CartPole-v1", render_mode="human")

    print(f"随机策略测试 {n_episodes} 局...")
    print("(关闭窗口或按 Ctrl+C 退出)\n")

    for ep in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = np.random.randint(0, 2)  # 随机选择动作
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            time.sleep(0.02)

        print(f"第 {ep+1} 局: {total_reward:.0f} 步")

    env.close()
    print("\n测试完成!")


if __name__ == "__main__":
    visualize_random(n_episodes=5)
