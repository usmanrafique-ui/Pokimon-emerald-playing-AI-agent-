import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from sb3_contrib import RecurrentPPO
from pokemon_env import PokemonEmeraldEnv

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ========================
# LOAD RECORDINGS
# ========================
recordings = glob.glob("gameplay_recording_*.pkl")
if not recordings:
    print("No recording found! Run record_gameplay.py first.")
    exit()

recording_file = max(recordings, key=os.path.getmtime)
print(f"Loading: {recording_file}")

with open(recording_file, 'rb') as f:
    data = pickle.load(f)

observations = data['observations']
actions = np.array(data['actions'])
print(f"Loaded {len(observations)} frames")

# ========================
# FILTER + BALANCE
# ========================
action_counts = Counter(actions)
print("Raw action distribution:", dict(action_counts))

valid_mask = actions < 7
observations = observations[valid_mask]
actions = actions[valid_mask]
print(f"After filtering invalid actions: {len(observations)} frames")

action_counts = Counter(actions)
max_per_action = min(action_counts.values()) * 3
balanced_idx = []
action_sample_count = Counter()

for i, a in enumerate(actions[:-1]):
    if action_sample_count[a] < max_per_action:
        balanced_idx.append(i)
        action_sample_count[a] += 1

balanced_idx = np.array(balanced_idx)
print(f"Balanced dataset: {len(balanced_idx)} frames")
print("Balanced distribution:", dict(Counter(actions[balanced_idx])))

# ========================
# ADD ACTION NOISE (5%)
# ========================
noisy_actions = actions[balanced_idx].copy()
noise_mask = np.random.random(len(noisy_actions)) < 0.05
noisy_actions[noise_mask] = np.random.randint(0, 7, noise_mask.sum())

# ========================
# PREPARE TENSORS
# ========================
obs_raw = observations[balanced_idx]
obs_cf  = obs_raw.transpose(0, 3, 1, 2)  # (N, 1, 84, 84)

obs_tensor  = torch.tensor(obs_cf.astype(np.float32) / 255.0, dtype=torch.float32)
acts_tensor = torch.tensor(noisy_actions, dtype=torch.long)

print(f"obs_tensor shape : {obs_tensor.shape}")
print(f"acts_tensor shape: {acts_tensor.shape}")

# ========================
# BUILD ENVIRONMENT + MODEL
# ========================
env = DummyVecEnv([lambda: PokemonEmeraldEnv()])

model = RecurrentPPO(
    "CnnLstmPolicy",
    env,
    device=device,
    learning_rate=3e-4,
    n_steps=512,
    batch_size=64,
    n_epochs=4,
    gamma=0.99,
    ent_coef=0.01,
    verbose=1,
    tensorboard_log="./tb_logs/"
)

policy = model.policy.to(device)


def get_logits(policy, obs_batch):
    """
    Full forward pass: CNN -> mlp_extractor -> LSTM -> action_net
    LSTM state is zeroed (each frame treated independently during BC).
    """
    B = obs_batch.shape[0]

    # 1. CNN
    features = policy.extract_features(obs_batch, policy.pi_features_extractor)

    # 2. Shared MLP layers
    latent_pi, _ = policy.mlp_extractor(features)

    # 3. LSTM — needs shape (seq_len=1, batch, features)
    latent_seq = latent_pi.unsqueeze(0)
    h = torch.zeros(policy.lstm_actor.num_layers, B,
                    policy.lstm_actor.hidden_size, device=device)
    c = torch.zeros_like(h)
    lstm_out, _ = policy.lstm_actor(latent_seq, (h, c))
    lstm_out = lstm_out.squeeze(0)  # back to (B, hidden_size)

    # 4. Action head
    return policy.action_net(lstm_out)


# Quick shape sanity check before training starts
print("\n--- Shape check ---")
with torch.no_grad():
    _logits = get_logits(policy, obs_tensor[:2].to(device))
    print(f"Logits shape: {_logits.shape}  (expected: [2, 7])")
assert _logits.shape == (2, 7), "Shape mismatch! Check policy architecture."
print("Shape check passed.\n")


# ========================
# PHASE 1: BEHAVIORAL CLONING
# ========================
print("=" * 50)
print("Phase 1: Behavioral Cloning (custom loop)...")
print("=" * 50)

dataset    = TensorDataset(obs_tensor, acts_tensor)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
loss_fn   = nn.CrossEntropyLoss()

BC_EPOCHS = 30
best_loss = float("inf")

for epoch in range(BC_EPOCHS):
    policy.train()
    total_loss    = 0.0
    total_correct = 0
    total_samples = 0

    for obs_batch, act_batch in dataloader:
        obs_batch = obs_batch.to(device)
        act_batch = act_batch.to(device)

        logits = get_logits(policy, obs_batch)
        loss   = loss_fn(logits, act_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        preds = logits.argmax(dim=1)
        total_correct += (preds == act_batch).sum().item()
        total_samples += len(act_batch)
        total_loss    += loss.item() * len(act_batch)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples * 100

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(policy.state_dict(), "bc_best_policy.pt")

    print(f"Epoch {epoch+1:02d}/{BC_EPOCHS} | loss: {avg_loss:.4f} | acc: {accuracy:.1f}%")

# Load best checkpoint
policy.load_state_dict(torch.load("bc_best_policy.pt", map_location=device))
print(f"\nBest BC loss: {best_loss:.4f}")

# Validation
policy.eval()
sample_size = min(500, len(obs_tensor))
sample_idx  = np.random.choice(len(obs_tensor), sample_size, replace=False)

with torch.no_grad():
    logits   = get_logits(policy, obs_tensor[sample_idx].to(device))
    preds    = logits.argmax(dim=1)
    accuracy = (preds == acts_tensor[sample_idx].to(device)).float().mean().item() * 100

print(f"Validation accuracy: {accuracy:.1f}%")
if accuracy < 30:
    print("⚠️  Low BC accuracy — try recording more varied gameplay!")
else:
    print("✅  BC training successful!")

# Transfer to SB3 model
model.policy.load_state_dict(policy.state_dict())
model.save("pokemon_imitation_model")
print("Saved imitation model as pokemon_imitation_model.zip")

# ========================
# PHASE 2: PPO FINE-TUNING
# ========================
print("=" * 50)
print("Phase 2: PPO Fine-Tuning...")
print("=" * 50)

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("tb_logs", exist_ok=True)

checkpoint_callback = CheckpointCallback(
    save_freq=10000,
    save_path="./checkpoints/",
    name_prefix="pokemon_imitation_ppo"
)

model.learn(
    total_timesteps=1_000_000,
    callback=checkpoint_callback,
    reset_num_timesteps=False
)

model.save("pokemon_rnn_final")
print("=" * 50)
print("Training complete! Run evaluate.py to test!")
print("=" * 50)