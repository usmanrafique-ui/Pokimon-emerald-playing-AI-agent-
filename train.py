import os
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from pokemon_env import PokemonEmeraldEnv

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("tb_logs", exist_ok=True)

def make_env():
    return PokemonEmeraldEnv()

env = DummyVecEnv([make_env for _ in range(1)])

checkpoint_callback = CheckpointCallback(
    save_freq=50000,
    save_path="./checkpoints/",
    name_prefix="pokemon_rnn"
)

model = RecurrentPPO(
    "CnnLstmPolicy",
    env,
    learning_rate=3e-4,
    n_steps=512,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    verbose=1,
    tensorboard_log="./tb_logs/"
)

print("Starting RNN training...")
print("Using CnnLstmPolicy - CNN + LSTM combined!")

model.learn(
    total_timesteps=1_000_000,
    callback=checkpoint_callback
)

model.save("pokemon_rnn_final")
print("Training complete! Model saved as pokemon_rnn_final.zip")