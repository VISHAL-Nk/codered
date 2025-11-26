from ai2thor.controller import Controller
from pynput.keyboard import Key, Listener, KeyCode

# Initialize the AI2-THOR controller with a kitchen scene
# This loads the 3D kitchen environment and spawns the agent
controller = Controller(
    scene="FloorPlan1",            # Loads a basic kitchen scene
    width=800,                     # Window width
    height=600,                    # Window height
    renderDepthImage=False,        # Disable depth rendering for simplicity
    renderInstanceSegmentation=False  # Disable segmentation for simplicity
)

# Get the initial event to access metadata
event = controller.step("Pass")

# Print environment metadata
print("Kitchen simulation launched successfully.")
print("Agent state:", event.metadata['agent'])  # Includes position, rotation, etc.
print("Number of detected objects:", len(event.metadata['objects']))
print("Sample object names:", [obj['name'] for obj in event.metadata['objects'][:10]])  # First 10 objects

# Function to handle key presses for WASD movement
def on_press(key):
    try:
        if key.char == 'w':
            event = controller.step("MoveAhead")
            print("Moved ahead. Position:", event.metadata['agent']['position'])
        elif key.char == 's':
            event = controller.step("MoveBack")
            print("Moved back. Position:", event.metadata['agent']['position'])
        elif key.char == 'a':
            event = controller.step("MoveLeft")
            print("Moved left. Position:", event.metadata['agent']['position'])
        elif key.char == 'd':
            event = controller.step("MoveRight")
            print("Moved right. Position:", event.metadata['agent']['position'])
        elif key.char == 'q':
            print("Exiting simulation...")
            return False  # Stop the listener
    except AttributeError:
        pass  # Ignore special keys

# Interactive control with WASD keys
print("\nUse WASD keys to move the agent:")
print("W: Move Ahead, S: Move Back, A: Move Left, D: Move Right")
print("Q: Quit")
print("The 3D window is open; control via keyboard.")

with Listener(on_press=on_press) as listener:
    listener.join()

controller.stop()
