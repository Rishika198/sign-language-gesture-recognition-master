"""
run.py
Convenience entry point for running the Sign Language Gesture Recognition project.
Usage:
  python run.py camera      # Launches the Live Camera Gesture Recognition with Voice Output
  python run.py app         # Launches the Streamlit interactive Web GUI
  python run.py pipeline    # Runs complete training & testing pipeline
  python run.py eval        # Evaluates the trained model on test data
"""
import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

if __name__ == '__main__':
    command = sys.argv[1].lower() if len(sys.argv) > 1 else 'camera'

    os.chdir(SCRIPT_DIR)

    if command == 'camera':
        cmd = [sys.executable, os.path.join(SCRIPT_DIR, "live_camera.py")] + sys.argv[2:]
        sys.exit(subprocess.call(cmd))
    elif command == 'pipeline':
        cmd = [sys.executable, os.path.join(SCRIPT_DIR, "pipeline.py")] + sys.argv[2:]
        sys.exit(subprocess.call(cmd))
    elif command == 'app':
        cmd = ["streamlit", "run", os.path.join(SCRIPT_DIR, "app.py")] + sys.argv[2:]
        sys.exit(subprocess.call(cmd))
    elif command == 'eval':
        cmd = [sys.executable, os.path.join(SCRIPT_DIR, "rnn_eval.py"), "predicted-frames-GlobalPool-test.pkl", "pool.pth"] + sys.argv[2:]
        sys.exit(subprocess.call(cmd))
    else:
        print(f"Unknown command: {command}")
        print("Usage: python run.py [camera | app | pipeline | eval]")
        sys.exit(1)
