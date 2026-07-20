import gymnasium as gym
import numpy as np
from gymnasium import spaces
import pyautogui
import mss
import cv2
import time
from collections import deque

class PokemonEmeraldEnv(gym.Env):
    def __init__(self):
        super(PokemonEmeraldEnv, self).__init__()

        # Reduced action space - remove useless actions
        # 0=Up, 1=Down, 2=Left, 3=Right, 4=A, 5=B, 6=Start
        self.action_space = spaces.Discrete(7)
        
        # FIX: Channel-first (C, H, W) so SB3's NatureCNN recognizes it as a valid image space
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(1, 84, 84), dtype=np.uint8
        )

        self.buttons = ['up', 'down', 'left', 'right', 'x', 'z', 'enter']

        # Game state
        self.steps = 0
        self.total_reward = 0
        self.prev_screen = None
        self.game_region = None

        # Exploration
        self.visited_screens = {}
        self.action_history = deque(maxlen=30)
        self.screen_history = deque(maxlen=15)
        self.exploration_count = 0
        self.loop_penalty_count = 0

        # Battle tracking
        self.in_battle = False
        self.prev_in_battle = False
        self.battle_steps = 0
        self.battle_count = 0
        self.battle_action_variety = deque(maxlen=10)

        # Dialogue tracking
        self.in_dialogue = False
        self.prev_in_dialogue = False
        self.dialogue_count = 0

        # Outdoor tracking
        self.is_outdoor = False
        self.prev_is_outdoor = False

        # Milestones — each triggers ONCE
        self.milestones = {
            "left_house": False,
            "reached_route": False,
            "talked_to_npc": False,
            "first_battle": False,
            "won_battle": False,
            "reached_new_area": False,
        }

    def _find_mgba_window(self):
        import pygetwindow as gw
        windows = gw.getWindowsWithTitle('mGBA')
        if windows:
            w = windows[0]
            return {"top": w.top, "left": w.left,
                    "width": w.width, "height": w.height}
        return {"top": 0, "left": 0, "width": 480, "height": 320}

    def _get_screenshot(self):
        if self.game_region is None:
            self.game_region = self._find_mgba_window()
        with mss.mss() as sct:
            screenshot = sct.grab(self.game_region)
            img = np.array(screenshot)
            gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            resized = cv2.resize(gray, (84, 84))
            # FIX: Return uint8 channel-first (1, 84, 84) to match observation_space
            return resized.reshape(1, 84, 84).astype(np.uint8)

    def _press_button(self, button_name):
        import pygetwindow as gw
        windows = gw.getWindowsWithTitle('mGBA')
        if windows:
            try:
                windows[0].activate()
            except:
                pass
        if button_name != 'none':
            pyautogui.keyDown(button_name)
            time.sleep(0.05)
            pyautogui.keyUp(button_name)
            time.sleep(0.05)

    def _is_in_battle(self, screen):
        # screen is now (1, 84, 84) uint8 — normalize inline for detection logic
        s = screen[0].astype(np.float32) / 255.0
        top = s[:8, :].mean()
        bottom = s[76:, :].mean()
        return top < 0.1 and bottom < 0.1

    def _is_in_dialogue(self, screen):
        s = screen[0].astype(np.float32) / 255.0
        bottom_box = s[65:80, 5:79]
        return bottom_box.mean() > 0.82

    def _is_outdoor(self, screen):
        s = screen[0].astype(np.float32) / 255.0
        return s.std() > 0.22

    def _get_screen_hash(self, screen):
        # screen is (1, 84, 84) uint8
        small = cv2.resize(screen[0], (28, 28))
        quantized = (small // 32).astype(np.uint8)  # quantize to 8 levels
        return hash(quantized.tobytes())

    def _is_looping(self):
        if len(self.action_history) < 10:
            return False
        recent = list(self.action_history)[-10:]
        if len(set(recent)) <= 2:
            return True
        if len(self.screen_history) >= 8:
            recent_screens = list(self.screen_history)[-8:]
            if len(set(recent_screens)) <= 2:
                return True
        return False

    def _calculate_reward(self, obs):
        reward = -0.002

        screen_hash = self._get_screen_hash(obs)
        self.screen_history.append(screen_hash)

        self.in_battle = self._is_in_battle(obs)
        self.in_dialogue = self._is_in_dialogue(obs)
        self.is_outdoor = self._is_outdoor(obs)

        # ========================
        # MILESTONE REWARDS (one time)
        # ========================
        if not self.milestones["left_house"] and self.is_outdoor:
            reward += 8.0
            self.milestones["left_house"] = True
            print("🏠 MILESTONE: Left house! +8")

        if (self.milestones["left_house"] and
            not self.milestones["reached_route"] and
            self.is_outdoor and self.steps > 30):
            reward += 5.0
            self.milestones["reached_route"] = True
            print("🌿 MILESTONE: On route! +5")

        if self.in_dialogue and not self.prev_in_dialogue:
            if not self.milestones["talked_to_npc"]:
                reward += 3.0
                self.milestones["talked_to_npc"] = True
                print("🗣️ MILESTONE: Talked to NPC! +3")
            else:
                reward += 0.3
            self.dialogue_count += 1

        if self.in_battle and not self.prev_in_battle:
            self.battle_steps = 0
            self.battle_action_variety.clear()
            if not self.milestones["first_battle"]:
                reward += 8.0
                self.milestones["first_battle"] = True
                print("⚔️ MILESTONE: First battle! +8")
            else:
                reward += 3.0
            self.battle_count += 1

        if not self.in_battle and self.prev_in_battle:
            if self.battle_steps > 3:
                if not self.milestones["won_battle"]:
                    reward += 15.0
                    self.milestones["won_battle"] = True
                    print("🏆 MILESTONE: Won first battle! +15")
                else:
                    reward += 7.0
                if len(set(self.battle_action_variety)) >= 3:
                    reward += 2.0

        if (not self.milestones["reached_new_area"] and
            self.exploration_count > 30 and self.steps > 300):
            reward += 20.0
            self.milestones["reached_new_area"] = True
            print("🏙️ MILESTONE: New area! +20")

        # ========================
        # EXPLORATION REWARDS
        # ========================
        visit_count = self.visited_screens.get(screen_hash, 0)
        if visit_count == 0:
            reward += 0.8
            self.exploration_count += 1
        elif visit_count < 5:
            reward += 0.1
        elif visit_count < 20:
            reward -= 0.05
        elif visit_count < 50:
            reward -= 0.15
        else:
            reward -= 0.4

        self.visited_screens[screen_hash] = visit_count + 1

        # ========================
        # BATTLE REWARDS
        # ========================
        if self.in_battle:
            self.battle_steps += 1
            self.battle_action_variety.append(
                self.action_history[-1] if self.action_history else 0
            )
            if len(self.battle_action_variety) > 2:
                if len(set(list(self.battle_action_variety)[-3:])) >= 2:
                    reward += 0.1

        # ========================
        # ANTI-LOOP PENALTIES
        # ========================
        if self._is_looping():
            reward -= 0.5
            self.loop_penalty_count += 1

        recent_actions = list(self.action_history)
        b_count = recent_actions[-10:].count(5) if len(recent_actions) >= 10 else 0
        if b_count > 4:
            reward -= 1.0

        if self.is_outdoor and not self.prev_is_outdoor:
            reward += 0.5

        self.prev_in_battle = self.in_battle
        self.prev_in_dialogue = self.in_dialogue
        self.prev_is_outdoor = self.is_outdoor

        return reward

    def step(self, action):
        self.action_history.append(action)

        self._press_button(self.buttons[action])
        time.sleep(0.1)

        obs = self._get_screenshot()
        reward = self._calculate_reward(obs)
        self.total_reward += reward
        self.steps += 1

        done = self.steps >= 10000
        truncated = False
        info = {
            "steps": self.steps,
            "total_reward": self.total_reward,
            "explored_screens": self.exploration_count,
            "battles": self.battle_count,
            "loop_penalties": self.loop_penalty_count,
            "in_battle": self.in_battle,
            "milestones": self.milestones,
            "dialogues": self.dialogue_count,
        }

        return obs, reward, done, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.steps = 0
        self.total_reward = 0
        self.prev_screen = None
        self.game_region = self._find_mgba_window()

        self.visited_screens = {}
        self.action_history = deque(maxlen=30)
        self.screen_history = deque(maxlen=15)
        self.exploration_count = 0
        self.loop_penalty_count = 0

        self.in_battle = False
        self.prev_in_battle = False
        self.battle_steps = 0
        self.battle_count = 0
        self.battle_action_variety = deque(maxlen=10)

        self.milestones = {
            "left_house": False,
            "reached_route": False,
            "talked_to_npc": False,
            "first_battle": False,
            "won_battle": False,
            "reached_new_area": False,
        }

        self.in_dialogue = False
        self.prev_in_dialogue = False
        self.dialogue_count = 0
        self.is_outdoor = False
        self.prev_is_outdoor = False

        obs = self._get_screenshot()
        return obs, {}

    def render(self):
        print(f"\n{'='*50}")
        print(f"Steps: {self.steps} | Reward: {self.total_reward:.2f}")
        print(f"Explored: {self.exploration_count} | Battles: {self.battle_count}")
        print(f"Dialogues: {self.dialogue_count} | Loop penalties: {self.loop_penalty_count}")
        print(f"In Battle: {self.in_battle} | Outdoor: {self.is_outdoor}")
        print(f"Milestones: {[k for k,v in self.milestones.items() if v]}")
        print(f"{'='*50}")

    def close(self):
        pass
