#!/bin/bash

BACKEND=cuda
SCENE=garden
DATA_ROOT=data/360_v2
DATA_DIR="$DATA_ROOT"/"$SCENE"
EXPERIMENT=360_v2/"$SCENE"/"$BACKEND"

if [ "x$1" != "x" ]; then
    BACKEND=$1
fi

if [ "x$2" != "x" ]; then
    SCENE=$2
fi

#rm -rf exp/$EXPERIMENT


#
# run zipnerf training
#
echo ""
echo ""
echo "========================================================"
echo "==========  run zipnerf training $BACKEND $SCENE  =========="
echo "========================================================"
echo ""
echo ""

start_time=$(date +%s.%N)  # Record start time
bash $(pwd)/run_train.sh $BACKEND $SCENE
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
echo "==========  run zipnerf render $BACKEND $SCENE  =========="
echo "======================================================"
echo ""
echo ""
start_time=$(date +%s.%N)  # Record start time
bash $(pwd)/run_render.sh $BACKEND $SCENE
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
echo "==========  run zipnerf eval $BACKEND $SCENE  =========="
echo "===================================================="
echo ""
echo ""
start_time=$(date +%s.%N)  # Record start time
bash $(pwd)/run_eval.sh $BACKEND $SCENE
end_time=$(date +%s.%N)  # Record end time
eval_time=$(printf "%.3f" $(echo "$end_time - $start_time" | bc))
echo "Evaluate elapsed time: $eval_time seconds"
echo ""
echo ""


#save elapsed_time to log file
echo "==========================================" > exp/${EXPERIMENT}/log_summary.txt
echo "==========  run zipnerf $BACKEND $SCENE  ==========" >> exp/${EXPERIMENT}/log_summary.txt
echo "==========================================" >> exp/${EXPERIMENT}/log_summary.txt
echo "$(lscpu | grep 'Model name')" >> exp/${EXPERIMENT}/log_summary.txt
echo "$(clinfo | grep -E 'Device Name.*Arc|Device Name.*NVIDIA')" >> exp/${EXPERIMENT}/log_summary.txt
echo "Training elapsed time: $train_time seconds" >> exp/${EXPERIMENT}/log_summary.txt
echo "Render elapsed time: $render_time seconds" >> exp/${EXPERIMENT}/log_summary.txt
echo "Evaluate elapsed time: $eval_time seconds" >> exp/${EXPERIMENT}/log_summary.txt

