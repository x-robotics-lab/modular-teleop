import sys
sys.path.insert(0, './')
import time
from math import pi, sin
from ah_wrapper import AHSerialClient


def main():
    gripper1 = AHSerialClient(
        port='/dev/ttyUSB0', write_thread=False, read_thread=True, rate_hz=100
    )
    gripper2 = AHSerialClient(
        port='/dev/ttyUSB1', write_thread=False, read_thread=True, rate_hz=100
    )
    for gripper in [gripper1, gripper2]:
        try:
            for _ in range(200):
                current_time = time.time()
                # ----
                pos = [30, 30, 30, 30, 30, -30]
                for i in range(0, len(pos)):
                    ft = current_time * 3 + i * (2 * pi) / 12
                    pos[i] = (0.5 * sin(ft) + 0.5) * 45 + 15
                pos[5] = -pos[5]
                # ----
                gripper.set_position(positions=pos, reply_mode=1)  # Update command
                gripper.send_command()  # Send command
                time.sleep(1 / gripper1.rate_hz)
                gripper_pos = gripper.hand.get_position()
                if gripper_pos is not None:
                    print("Hand 1 Target " + " | ".join(f"{num:.2f}" for num in pos))
                    print("Hand 1 Position " + " | ".join(f"{num:.2f}" for num in gripper_pos))
        except KeyboardInterrupt:
            pass
        finally:
            gripper.close()


if __name__ == '__main__':
    main()
