"""One-time setup of the AVD: install and configure the AndroidWorld apps on a running, writable emulator.

    python setup_apps.py [--console_port 5554] [--grpc_port 8554]

This is upstream's emulator setup (run.py --perform_emulator_setup) without running a task, so it calls no model.
Needs the android_world package on PYTHONPATH and ANDROID_HOME.
"""

import argparse
import os

from android_world.env import env_launcher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--console_port", type=int, default=5554)
    ap.add_argument("--grpc_port", type=int, default=8554)
    a = ap.parse_args()
    env = env_launcher.load_and_setup_env(
        console_port=a.console_port, emulator_setup=True,
        adb_path=os.path.join(os.environ["ANDROID_HOME"], "platform-tools", "adb"), grpc_port=a.grpc_port)
    env.close()
    print("apps installed")


if __name__ == "__main__":
    main()
