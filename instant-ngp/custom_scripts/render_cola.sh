DATA_DIR=/mnt/ssd/alice/instant-ngp/data
SCENE=cola
EXPERIMENT_DIR=$DATA_DIR/$SCENE/experiment/log23_100000
export CUDA_VISIBLE_DEVICES=0

# for render
python scripts/run.py \
--mode=nerf \
--test_data_dir="$DATA_DIR"/"$SCENE" \
--test_transforms="$EXPERIMENT_DIR"/transforms_test.json \
--load_snapshot="$EXPERIMENT_DIR"/snapshot.msgpack 