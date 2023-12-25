#!/bin/bash

#
# run zipnerf training
#
SCENE=garden

DATA_ROOT=data
DATA_DIR="$DATA_ROOT"/"$SCENE"

if [ "x$1" != "x" ]; then
    SCENE=$1
fi


start_zipnerf()
{
    if [ "x$1" != "x" ]; then
        BACKEND=$1
    fi

    if [ "x$2" != "x" ]; then
        SCENE=$2
    fi

    if [ "x$3" != "x" ]; then
        NERFACC_SAMPLE=$3
    fi

    #rm -rf exp/$EXPERIMENT
    if [[ $NERFACC_SAMPLE =~ ^True$ ]]; then
        EXPERIMENT="$SCENE"/"$BACKEND"/"importance_sampling" 
    else
        EXPERIMENT="$SCENE"/"$BACKEND"/"sample_intervals" 
    fi

    #
    # run zipnerf training
    #
    echo ""
    echo ""
    echo "========================================================"
    echo "==========  run zipnerf training $EXPERIMENT =========="
    echo "========================================================"
    echo ""
    echo ""

    start_time=$(date +%s.%N)  # Record start time
    bash $(pwd)/run_train.sh $BACKEND $SCENE $NERFACC_SAMPLE
    end_time=$(date +%s.%N)  # Record end time
    train_time=$(printf "%.3f" $(echo "$end_time - $start_time" | bc))
    echo "Training elapsed time: $train_time seconds"
    echo ""
    echo ""


    #
    # run zipnerf rendering
    #
    echo ""
    echo ""
    echo "======================================================"
    echo "==========  run zipnerf render $EXPERIMENT =========="
    echo "======================================================"
    echo ""
    echo ""
    start_time=$(date +%s.%N)  # Record start time
    bash $(pwd)/run_render.sh $BACKEND $SCENE $NERFACC_SAMPLE
    end_time=$(date +%s.%N)  # Record end time
    render_time=$(printf "%.3f" $(echo "$end_time - $start_time" | bc))
    echo "Render elapsed time: $render_time seconds"
    echo ""
    echo ""


    total_time=$(echo "$train_time + $render_time" | bc)
    echo "============================================================="
    echo "==========  zipnerf train + renderng time: $total_time  =========="
    echo "============================================================="


    #
    # run zipnerf evaluate
    #
    echo ""
    echo ""
    echo "===================================================="
    echo "==========  run zipnerf eval $EXPERIMENT  =========="
    echo "===================================================="
    echo ""
    echo ""
    start_time=$(date +%s.%N)  # Record start time
    bash $(pwd)/run_eval.sh $BACKEND $SCENE $NERFACC_SAMPLE
    end_time=$(date +%s.%N)  # Record end time
    eval_time=$(printf "%.3f" $(echo "$end_time - $start_time" | bc))
    echo "Evaluate elapsed time: $eval_time seconds"
    echo ""
    echo ""


    #save elapsed_time to log file
    echo "==========================================" > exp/${EXPERIMENT}/log_summary.txt
    echo "==========  run zipnerf $EXPERIMENT  ==========" >> exp/${EXPERIMENT}/log_summary.txt
    echo "==========================================" >> exp/${EXPERIMENT}/log_summary.txt
    echo "$(lscpu | grep 'Model name')" >> exp/${EXPERIMENT}/log_summary.txt
    echo "$(clinfo | grep -E 'Device Name.*Arc|Device Name.*NVIDIA')" >> exp/${EXPERIMENT}/log_summary.txt
    echo "Training elapsed time: $train_time seconds" >> exp/${EXPERIMENT}/log_summary.txt
    echo "Render elapsed time: $render_time seconds" >> exp/${EXPERIMENT}/log_summary.txt
    echo "Evaluate elapsed time: $eval_time seconds" >> exp/${EXPERIMENT}/log_summary.txt

}


echo ""
echo ""
echo "========================================================"
echo "==========  run zipnerf training dpcpp $SCENE importance_sampling =========="
echo "========================================================"
echo ""
echo ""
start_zipnerf dpcpp $SCENE True
echo ""
echo ""


echo ""
echo ""
echo "========================================================"
echo "==========  run zipnerf training dpcpp $SCENE sample_intervals =========="
echo "========================================================"
echo ""
echo ""
start_zipnerf dpcpp $SCENE False
echo ""
echo ""


echo ""
echo ""
echo "========================================================"
echo "==========  run zipnerf training cuda $SCENE importance_sampling =========="
echo "========================================================"
echo ""
echo ""
#start_zipnerf cuda $SCENE True
echo ""
echo ""


echo ""
echo ""
echo "========================================================"
echo "==========  run zipnerf training cuda $SCENE sample_intervals =========="
echo "========================================================"
echo ""
echo ""
#start_zipnerf cuda $SCENE False
echo ""
echo ""



