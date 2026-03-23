import os
import random
import subprocess

def generate_image(prompt):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"  

    command = [
        "python", "EDITOR.py",
        "--prompt", prompt,
        "--H", "512", "--W", "512",
        "--n_samples", "1",
        "--save_interval", 10,
    ]
    subprocess.run(command, env=env)

generate_image("A kitchen with a refrigerator, stove and oven with cabinets.")

