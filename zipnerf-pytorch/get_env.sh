#!/bin/bash

GRID_ENCODER_BACKEND=dpcpp
GPU_USED=intel

if [ "x$1" != "x" ]; then
    GRID_ENCODER_BACKEND=$1
fi
if [ "x$2" != "x" ]; then
    GPU_USED=$2
fi

# check parameter
if [ "$GRID_ENCODER_BACKEND" != "dpcpp" ] && [ "$GRID_ENCODER_BACKEND" != "cuda" ]; then
    echo "Invalid grid encoder backend: $GRID_ENCODER_BACKEND. Please choose from [dpcpp, cuda]."
    exit 1
fi
if [ "$GPU_USED" != "intel" ] && [ "$GPU_USED" != "nv" ]; then
    echo "Invalid specified gpu: $GPU_USED. Please choose from [intel, nv]."
    exit 1
fi

# set dpcpp system variables
source ~/intel/oneapi/setvars.sh #--include-intel-llvm

# build dpcpp toolchain 
if [ "x$DPCPP_HOME" == "x" ]; then
    DPCPP_HOME=~
fi

if [ ! -d "$DPCPP_HOME/llvm" ]; then
    git clone --config core.autocrlf=false https://github.com/intel/llvm $DPCPP_HOME/llvm -b sycl
    export PATH=$DPCPP_HOME/llvm/build/bin:$PATH
    export LD_LIBRARY_PATH=$DPCPP_HOME/llvm/build/lib:$LD_LIBRARY_PATH

    if [ "$GPU_USED" == "intel" ]; then
        python $DPCPP_HOME/llvm/buildbot/configure.py
        python $DPCPP_HOME/llvm/buildbot/compile.py
    else
        python $DPCPP_HOME/llvm/buildbot/configure.py --cuda 
        python $DPCPP_HOME/llvm/buildbot/compile.py
    fi
fi

# compile
if [ "$GRID_ENCODER_BACKEND" == "cuda" ]; then
    pip install gridencoder
elif [ "$GPU_USED" == "nv" ]; then
    cd gridencoder/dpcpp && make
    cd ../..
    cd segment_coo/dpcpp && make
    cd ../..
    cd internal/speedup && make
    cd ../..
else
    export CPLUS_INCLUDE_PATH=/usr/include/c++/12
    cd gridencoder/dpcpp && make DEVICE=INTEL_GPU
    cd ../..
    cd segment_coo/dpcpp && make DEVICE=INTEL_GPU
    cd ../..
    cd internal/speedup && make DEVICE=INTEL_GPU
    cd ../..
fi
