"""Executa alguns passos do CartPole com o adaptador Gymnasium opcional."""


def main() -> None:
    try:
        import gymnasium as gym
    except ImportError:
        print('Instale a integração opcional: pip install "minitorch[gymnasium]"')
        return

    from minitorch.rl import GymnasiumAdapter

    raw_env = gym.make("CartPole-v1")
    env = GymnasiumAdapter(raw_env)
    try:
        observation, info = env.reset(seed=7)
        total_reward = 0.0
        for _ in range(100):
            action = raw_env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                observation, info = env.reset()
        print("Recompensa acumulada:", total_reward)
        print("Espaços:", env.observation_space, env.action_space)
    finally:
        env.close()


if __name__ == "__main__":
    main()
