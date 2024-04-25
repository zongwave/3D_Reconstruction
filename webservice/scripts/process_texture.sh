#! /bin/sh

input_path=$1
mesh_path="./${input_path}/mesh"
obj_path="./${input_path}/obj"

scene=$(basename "$input_path")

if [ ! -d ${mesh_path} ]; then
    echo "Error! No Mesh for $scene"
    exit 1
fi

if [ -d ${obj_path} ]; then
  rm -rf ${obj_path}
fi
mkdir -p ${obj_path}

echo "binding texture to mesh: ${mesh_path} ...... output to obj:{$obj_path}"
texrecon ${mesh_path}/images ${mesh_path}/fused_mesh.ply ${obj_path}/${scene} --outlier_removal=gauss_clamping --data_term=area --no_intermediate_results
