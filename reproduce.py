"""One command for a fresh Colab T4: python reproduce.py  -> results/practice.json"""
import os, subprocess, sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


run("benchmark/setup_t4.py")
run("-m", "pip", "install", "-q", "-r", "requirements.txt", "-r", "benchmark/requirements.txt")
run("benchmark/prepare_inputs.py", "--out", "public-inputs.json")
if not os.path.exists("engine/cost_model.json"):
    run("-m", "bench.profile_cost")
run("-m", "bench.run_practice", "--inputs", "public-inputs.json", "--out", "results/practice.json")
run("-m", "bench.summarize")
