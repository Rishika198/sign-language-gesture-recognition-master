"""
Root forwarder to sign-language-gesture-recognition-master/live_camera.py
"""
import os
import sys
import subprocess

TARGET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sign-language-gesture-recognition-master", "live_camera.py")

if __name__ == '__main__':
    sys.exit(subprocess.call([sys.executable, TARGET] + sys.argv[1:]))
