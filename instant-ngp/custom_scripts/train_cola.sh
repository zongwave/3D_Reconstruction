DATA_DIR=/mnt/ssd/alice/instant-ngp/data
SCENE=cola
EXPERIMENT_DIR=$DATA_DIR/$SCENE/experiment/log23_100000
# or the experiment can be an absolute path
export CUDA_VISIBLE_DEVICES=0

python scripts/run.py \
--mode=nerf \
--scene="$DATA_DIR"/"$SCENE" \
--save_snapshot="$EXPERIMENT_DIR"/snapshot.msgpack \
--n_step=100000