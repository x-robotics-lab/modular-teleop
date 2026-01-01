from dataclasses import dataclass

import tyro

from agents.diffusion.diffusion_agent_server import DiffusionAgentServer


def boolean_string(s):
    if s not in {"False", "True"}:
        raise ValueError("Not a valid boolean string")
    return s == "True"


@dataclass
class Args:
    port: str = "4321"
    ckpt_path: str = None


def launch_server(args: Args):
    server = DiffusionAgentServer(ckpt_path=args.ckpt_path, port=args.port)
    print(f"Starting inference server on {args.port}")

    print("Compiling inference")
    # server.compile_inference()
    print("Done. Inference available.")
    server.serve()


def main(args):
    launch_server(args)


if __name__ == "__main__":
    main(tyro.cli(Args))