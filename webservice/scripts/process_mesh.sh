#! /bin/sh

input_path=$1
mesh_path="./${input_path}/mesh"
obj_path="./${input_path}/obj"

scene=$(basename "$input_path")
echo "Extract mesh for $scene"

if [ ! -d ${mesh_path} ]; then
  mkdir -p ${mesh_path}
fi

if [ -d ${obj_path} ]; then
  rm -rf ${obj_path}
fi
mkdir -p ${obj_path}

echo "extract mesh from: ${input_path} ......"
gs-extract-mesh -m ${input_path} -o ${mesh_path}

echo "binding texture to mesh: ${mesh_path} ...... output to obj:{$obj_path}"
texrecon ${mesh_path}/images ${mesh_path}/fused_mesh.ply ${obj_path}/${scene} --outlier_removal=gauss_clamping --data_term=area --no_intermediate_results
