import tyro
import subprocess
from typing import Literal
from dataclasses import dataclass
from multiprocessing import Process
from envs.ability_hand_server import AbilityHandServer


@dataclass
class ServerConfig:
    gr1_api: Literal["rcs", "grx"] = "grx"


def create_hand_server():
    hand_server = AbilityHandServer()
    hand_server.serve()
    return


if __name__ == "__main__":
    config = tyro.cli(ServerConfig)
    p1 = Process(target=create_hand_server)
    p1.start()

    # Define the command and arguments as a list
    if config.gr1_api == "rcs":
        directory = "/home/gr1p24my0066/github/lilith/"
        command = ["python", "gr1rcs/gr1_rcs_server.py", "--rcs_config", "gr1rcs/config.yaml"]
    elif config.gr1_api == "grx":
        directory = "/home/gr1p24my0066/github/"
        command = ["grx", "run", "config_GR1_T2.yaml", "--namespace", "gr/my_awesome_robot"]
    else:
        raise NotImplementedError

    # Run the command and capture output in real time
    with subprocess.Popen(command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True) as process:
        for line in process.stdout:
            print(line, end="")  # Print each line as it comes in, without adding extra newlines

        # Optionally, capture any error messages
        stderr = process.stderr.read()
        if stderr:
            print("Error:", stderr)
