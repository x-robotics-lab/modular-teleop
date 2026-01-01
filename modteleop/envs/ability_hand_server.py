import zmq
import json
import numpy as np
import sys
sys.path.insert(0, './')
from ah_wrapper import AHSerialClient


class AbilityHandClient(object):
    def __init__(self, server_ip='192.168.137.254', port=5555):
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.connect(f"tcp://{server_ip}:{port}")
        print(f"Client connected to {server_ip}:{port}")

    def send_action(self, action):
        # Create a dictionary with action and additional metadata
        if type(action) != list:
            action = action.tolist()
        action_dict = {
            'action': action,  # Convert numpy array to list
        }

        # Send the dictionary as a JSON string
        # print(f"Sending action dictionary: {action_dict}")
        self._socket.send_string(json.dumps(action_dict))  # Serialize dictionary to JSON

        # Receive the observation dictionary from the server
        message = self._socket.recv_string()  # Receive as JSON string
        observation_dict = json.loads(message)  # Convert JSON string back to dictionary
        # print(f"Received observation dictionary: {observation_dict}")
        return observation_dict


class AbilityHandLocal(object):
    def __init__(self):
        self._left_hand = AHSerialClient(
            port='/dev/ttyUSB1', write_thread=False, read_thread=True, rate_hz=100
        )
        self._right_hand = AHSerialClient(
            port='/dev/ttyUSB0', write_thread=False, read_thread=True, rate_hz=100
        )
        self._left_hand.set_position(positions=[30, 30, 30, 30, 30, -30], reply_mode=1)
        self._left_hand.send_command()  # Send command
        self._right_hand.set_position(positions=[30, 30, 30, 30, 30, -30], reply_mode=1)
        self._right_hand.send_command()
        while self._left_hand.hand.get_position() is None or self._right_hand.hand.get_position() is None:
            print('waiting hand joints')
            import time
            time.sleep(0.02)
            continue
        self.hand_joints = np.concatenate([
            self._left_hand.hand.get_position(),
            self._right_hand.hand.get_position(),
        ])
        assert type(self._left_hand.hand.get_fsr()) is list, 'touch array type wrong'
        self.hand_touch = self._left_hand.hand.get_fsr() + self._right_hand.hand.get_fsr()

    def send_action(self, action):
        if type(action) != list:
            action = action.tolist()
        self._left_hand.set_position(positions=action[:6], reply_mode=1)  # Update command
        self._left_hand.send_command()  # Send command
        self._right_hand.set_position(positions=action[6:], reply_mode=1)  # Update command
        self._right_hand.send_command()  # Send command
        self.hand_joints = np.concatenate([
            self._left_hand.hand.get_position(),
            self._right_hand.hand.get_position(),
        ])
        assert type(self._left_hand.hand.get_fsr()) is list, 'touch array type wrong'
        self.hand_touch = self._left_hand.hand.get_fsr() + self._right_hand.hand.get_fsr()

        observation_dict = {
            "states": self.hand_joints.tolist(),
            "hand_touch": self.hand_touch,
            "status": "OK",
        }
        return observation_dict

    def close(self):
        """Properly stop all camera pipelines."""
        self._left_hand.close()
        self._right_hand.close()
        print("Ability Hand Stopped.")

    def __del__(self):
        # Ensure that if the object is garbage collected, pipelines are stopped
        try:
            self.close()
        except Exception as e:
            print(f"Exception during ability hand cleanup: {e}")


class AbilityHandServer(object):
    def __init__(self, port=5555):
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.REP)
        self._socket.bind(f"tcp://*:{port}")
        self._left_hand = AHSerialClient(
            port='/dev/ttyUSB1', write_thread=True, read_thread=True, rate_hz=100
        )
        self._right_hand = AHSerialClient(
            port='/dev/ttyUSB2', write_thread=True, read_thread=True, rate_hz=100
        )

    def serve(self):
        while True:
            # Wait for the next request from the client
            message = self._socket.recv_string()  # Receive the dictionary as JSON string
            action_dict = json.loads(message)  # Convert JSON string back to dictionary

            self._left_hand.set_position(positions=action_dict['action'][:6], reply_mode=1)  # Update command
            self._left_hand.send_command()  # Send command

            self._right_hand.set_position(positions=action_dict['action'][6:], reply_mode=1)  # Update command
            self._right_hand.send_command()  # Send command

            if self._left_hand.hand.get_position() is None or self._right_hand.hand.get_position() is None:
                hand_joints = np.zeros(12)
                hand_touch = [0] * 60
            else:
                hand_joints = np.concatenate([
                    self._left_hand.hand.get_position(),
                    self._right_hand.hand.get_position(),
                ])
                assert type(self._left_hand.hand.get_fsr()) is list, 'touch array type wrong'
                hand_touch = self._left_hand.hand.get_fsr() + self._right_hand.hand.get_fsr()

            observation_dict = {
                "states": hand_joints.tolist(),
                "hand_touch": hand_touch,
                "status": "OK",
            }
            # Send the observation dictionary back to the client as a JSON string
            self._socket.send_string(json.dumps(observation_dict))  # Serialize dictionary to JSON


if __name__ == '__main__':
    hand_server = AbilityHandServer()
    hand_server.serve()
