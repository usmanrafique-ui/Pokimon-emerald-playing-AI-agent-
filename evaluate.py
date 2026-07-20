import numpy as np
from sb3_contrib import RecurrentPPO
from pokemon_env import PokemonEmeraldEnv

model = RecurrentPPO.load("pokemon_rnn_final")
env = PokemonEmeraldEnv()

print("=== Pokemon Emerald RNN AI Evaluation ===")
print("Running 5 episodes...\n")

total_rewards = []

for episode in range(5):
    obs, info = env.reset()
    done = False
    episode_reward = 0
    steps = 0
    lstm_states = None
    episode_start = True

    while not done:
        action, lstm_states = model.predict(
            obs,
            state=lstm_states,
            episode_start=episode_start,
            deterministic=True
        )
        obs, reward, done, truncated, info = env.step(action)
        episode_reward += reward
        episode_start = done
        steps += 1

        if steps % 1000 == 0:
            env.render()

    total_rewards.append(episode_reward)
    print(f"Episode {episode+1}: Steps={steps} | Reward={episode_reward:.2f}")

print(f"\nAverage Reward: {np.mean(total_rewards):.2f}")
env.close()