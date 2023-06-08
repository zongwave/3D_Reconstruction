# build_dpcpp_backend.py

import os
import subprocess

def compile_backend():
    try:
        makefile_dir = os.path.dirname(os.path.abspath(__file__))
        subprocess.run(['make'], check=True, cwd=makefile_dir)
        print('Makefile execution completed.')
    except subprocess.CalledProcessError as e:
        print(f"Makefile execution failed with error: {e}")

