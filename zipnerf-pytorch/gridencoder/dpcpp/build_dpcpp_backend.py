# build_dpcpp_backend.py

import os
import subprocess

def compile_backend(build_test=False, device='cuda'):
    try:
        makefile_dir = os.path.dirname(os.path.abspath(__file__))
        make_command = ['make']
        if build_test:
            make_command.append('BUILD_TEST_MODULE=1')
        if device == 'cuda':
            make_command.append('DEVICE=NVIDIA_GPU')
        if device == 'intel':
            make_command.append('DEVICE=INTEL_GPU')

        subprocess.run(make_command, check=True, cwd=makefile_dir)
        print('Makefile execution completed.')
    except subprocess.CalledProcessError as e:
        print(f"Makefile execution failed with error: {e}")

