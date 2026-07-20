import numpy as np
import mss
import cv2
import time
import pickle
import keyboard
from collections import deque

# Storage for recorded data
observations = []
actions = []

# Button mapping (same as our env)
BUTTON_MAP = {
    'up': 0,
    'down': 1,
    'left': 2,
    'right': 3,
    'x': 4,      # A button
    'z': 5,      # B button
    'enter': 6,  # Start
    'backspace': 7,  # Select
}

def get_mgba_region():
    import pygetwindow as gw
    windows = gw.getWindowsWithTitle('mGBA')
    if windows:
        w = windows[0]
        return {"top": w.top, "left": w.left,
                "width": w.width, "height": w.height}
    return {"top": 0, "left": 0, "width": 480, "height": 320}

def get_screenshot(region):
    with mss.mss() as sct:
        screenshot = sct.grab(region)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        resized = cv2.resize(gray, (84, 84))
        return resized.reshape(84, 84, 1)

def get_current_action():
    """Check which button is currently being pressed"""
    for button, action_id in BUTTON_MAP.items():
        if keyboard.is_pressed(button):
            return action_id
    return 8  # nothing pressed

print("=" * 50)
print("POKEMON EMERALD GAMEPLAY RECORDER")
print("=" * 50)
print("Controls:")
print("  Arrow keys = Move")
print("  X = A button")
print("  Z = B button")  
print("  Enter = Start")
print("  Backspace = Select")
print("")
print("Press F5 to START recording")
print("Press F6 to STOP and save")
print("Press F7 to QUIT without saving")
print("=" * 50)

region = get_mgba_region()
recording = False
frame_count = 0

print(f"mGBA window found at: {region}")
print("Waiting for F5 to start...")

while True:
    # Check control keys
    if keyboard.is_pressed('F5') and not recording:
        recording = True
        print("\n🔴 RECORDING STARTED! Play the game now!")
        time.sleep(0.5)  # debounce

    if keyboard.is_pressed('F6') and recording:
        recording = False
        print(f"\n⏹️ RECORDING STOPPED!")
        print(f"Recorded {len(observations)} frames")

        # Save the recorded data
        data = {
            'observations': np.array(observations),
            'actions': np.array(actions)
        }
        filename = f"gameplay_recording_{int(time.time())}.pkl"
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        print(f"✅ Saved to {filename}")
        print("Now run: py -3.12 train_imitation.py")
        break

    if keyboard.is_pressed('F7'):
        print("Quit without saving.")
        break

    if recording:
        # Capture screenshot
        obs = get_screenshot(region)
        action = get_current_action()

        observations.append(obs)
        actions.append(action)
        frame_count += 1

        # Show progress every 100 frames
        if frame_count % 100 == 0:
            print(f"Recorded {frame_count} frames... "
                  f"Last action: {list(BUTTON_MAP.keys())[action] if action < 8 else 'none'}")

        time.sleep(0.1)  # 10 fps recording
    else:
        time.sleep(0.05)