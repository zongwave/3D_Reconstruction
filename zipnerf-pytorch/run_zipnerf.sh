#!/bin/bash

BACKEND=cuda
if [ "x$1" != "x" ]; then
    BACKEND=$1
fi

SCENE=garden
if [ "x$2" != "x" ]; then
    SCENE=$2
fi
DATA_ROOT=data/360_v2
DATA_DIR="$DATA_ROOT"/"$SCENE"

EXPERIMENT=360_v2/"$SCENE"/"$BACKEND"


#rm -rf $EXPERIMENT


#
# run zipnerf training
#
echo ""
echo ""
echo "=========================================================================="
echo "=========================================================================="
echo "=========================================================================="
echo "===============  run zipnerf training $BACKEND $SCENE  =============="
echo "=========================================================================="
echo "=========================================================================="
echo "=========================================================================="
echo ""
echo ""
start_time=$(date +%s.%N)  # Record start time
$(pwd)/run_train.sh $1 $2
end_time=$(date +%s.%N)  # Record end time
train_time=$(printf "%.3f" $(echo "$end_time - $start_time" | bc))
echo "Training elapsed time: $train_time seconds"
echo ""
echo ""
echo "=========================================================================="
echo "=========================================================================="
echo "=========================================================================="
echo ""
echo ""


#
# run zipnerf rendering
#
echo ""
echo ""
echo "=========================================================================="
echo "=========================================================================="
echo "=========================================================================="
echo "===============  run zipnerf render $BACKEND $SCENE  =============="
echo "=========================================================================="
echo "=========================================================================="
echo "=========================================================================="
echo ""
echo ""
start_time=$(date +%s.%N)  # Record start time
$(pwd)/run_render.sh $1 $2
end_time=$(date +%s.%N)  # Record end time
render_time=$(printf "%.3f" $(echo "$end_time - $start_time" | bc))
echo "Render elapsed time: $render_time seconds"
echo ""
echo ""


total_time=$(echo "$train_time + $render_time" | bc)
echo "===============  total time (train + renderng time): $total_time  =============="
echo "=========================================================================="
echo "=========================================================================="




