import argparse
import numpy as np
import onnxruntime
import time
import torch
import onnx
import torchvision as tv
import onnxruntime.quantization as quantization
from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static, quant_pre_process, write_calibration_table, create_calibrator, CalibrationMethod
import os 
from modelopt.onnx.quantization.qdq_utils import qdq_to_dq


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_model", required=True, help="input model")
    parser.add_argument("--output_model", required=True, help="output model")
    parser.add_argument(
        "--calibrate_dataset", default="~/quan", help="calibration data set"
    )
    parser.add_argument(
        "--quant_format",
        default=QuantFormat.QDQ,
        type=QuantFormat.from_string,
        choices=list(QuantFormat),
    )
    parser.add_argument("--per_channel", default=False, type=bool)
    parser.add_argument("--trt", default=True, action='store_true')
    parser.add_argument("--pre_process", default=True, type=bool)
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    input_model_path = args.input_model
    output_model_path = args.output_model
    calibration_dataset_path = args.calibrate_dataset

    
    # Load the ONNX model
    model = onnx.load(input_model_path)
    out = qdq_to_dq(model, verbose=True)

    # Save the modified model
    onnx.save(out, output_model_path)
    # calibrator = create_calibrator(
    #     model=model_prep_path, 
    #     op_types_to_calibrate=None, 
    #     augmented_model_path=output_model_path, 
    #     calibrate_method=CalibrationMethod.MinMax
    # )
    # trt_cache_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)),'trt_engine_cache')
    # os.makedirs(trt_cache_dir, exist_ok=True)

    # calibrator.set_execution_providers(["CUDAExecutionProvider", "CPUExecutionProvider"])
    # calibrator.collect_data(data_reader=qdr)
    # write_calibration_table(calibrator.compute_data().data, dir=trt_cache_dir)
    # print("Calibrated and quantized model saved.")

    #print("benchmarking fp32 model...")
    #benchmark(input_model_path)

    #print("benchmarking int8 model...")
    #benchmark(output_model_path)


if __name__ == "__main__":
    main()