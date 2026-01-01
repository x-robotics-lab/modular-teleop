from pynput import keyboard

trigger_state = {"l": False, "r": False}


def listen_key(key):
    global trigger_state
    trigger_state[key.char] = True


def reset_key(key):
    global trigger_state
    trigger_state[key.char] = False


def start_listener():
    listener = keyboard.Listener(on_press=listen_key)
    listener2 = keyboard.Listener(on_release=reset_key)
    listener.start()
    listener2.start()


if __name__ == "__main__":
    start_listener()
    while True:
        print(trigger_state)
