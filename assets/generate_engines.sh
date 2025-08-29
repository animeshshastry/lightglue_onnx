#!/bin/bash
file=$1
shift

args=("$@")
arch=$(arch)

for i in "${!args[@]}"; do
  val="${args[$i]}"
  case $val in
    --useDLACore=*)
      if [ "$arch" != "aarch64" ]; then
        unset args[$i]
      else
        DLA="_dla${val#*=}"
      fi
      ;;
    --layerDeviceTypes=*)
      if [ "$arch" != "aarch64" ]; then
        unset args[$i]
      fi
      ;;
    --shapes=*)
      SHAPES="${val#*=}"
      ;;
    *)
      ;;
  esac
done

mkdir -p ./trt_engines
shm_id=$(sha256sum $file | awk '{print $1}')
model=${file##*/}
engine="${model%.*}_${shm_id}$DLA$SHAPES.engine"

embedded="${model%.*}_embedded$SHAPES.onnx"
if [ ! -f ./trt_engines/$engine ]; then
  echo "Building engine to embed $embedded"
  trtexec --allowGPUFallback --threads --builderOptimizationLevel=4 --onnx=$file --saveEngine=./trt_engines/$engine "${args[@]}"
  if [ $? -ne 0 ]; then
    exit 1
  fi
else
  echo "Using existing engine $embedded"
fi
ln -srf ./trt_engines/$engine ./trt_engines/${model%.*}$SHAPES.engine
python3 embed_model.py -p ./trt_engines/$engine -m $embedded
exit $?

