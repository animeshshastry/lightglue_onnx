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
from onnxruntime.quantization.registry import IntegerOpsRegistry, QDQRegistry, QLinearOpsRegistry
import os 
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.export_onnx import export_int8
from lightglue_onnx import SuperPointTRT
from lightglue_onnx.utils import load_image, rgb_to_grayscale
from lightglue_onnx.end2end import normalize_keypoints

class QuntizationDataReader(quantization.CalibrationDataReader):
    def __init__(self, torch_ds, batch_size, input_name):
        self.torch_dl = torch.utils.data.DataLoader(torch_ds, batch_size=batch_size, shuffle=False)

        self.input_name = input_name
        self.datasize = len(self.torch_dl)
        self.idx = 1000
        self.enum_data = iter(self.torch_dl)

    def to_numpy(self, pt_tensor):
        return pt_tensor.detach().cpu().numpy() if pt_tensor.requires_grad else pt_tensor.cpu().numpy()

    def get_next(self):
        batch = next(self.enum_data, None)
        self.idx += 1
        if batch is not None: # and self.idx < 500:
          return {self.input_name: self.to_numpy(batch[0])}
        else:
          return None

    def rewind(self):
        self.enum_data = iter(self.torch_dl)


def get_args():
    parser = argparse.ArgumentParser()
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

@torch.no_grad
def main():
    args = get_args()
    output_model_path = "./weights/superpoint_1024_quant.onnx"
    calibration_dataset_path = args.calibrate_dataset

    # model_prep_path = 'superpoint_prep.onnx'
    # Sample images for tracing
    image0, scales0 = load_image("./assets/DSC_0410.JPG")
    image1, scales1 = load_image("./assets/DSC_0411.JPG")
    image0 = rgb_to_grayscale(image0).cuda()
    image1 = rgb_to_grayscale(image1).cuda()
    
    train_dataset = tv.datasets.ImageFolder(
        calibration_dataset_path,
        tv.transforms.Compose([
           # tv.transforms.RandomResizedCrop(img_size, antialias=True),  # image size int or tuple
            # Add more transforms here
            tv.transforms.Grayscale(1),
            tv.transforms.ToTensor(),  # convert to tensor at the end
    ]))
    
    # quantization.shape_inference.quant_pre_process(input_model_path, model_prep_path, skip_symbolic_shape=True)
    # qdr = QuntizationDataReader(train_dataset, batch_size=1, input_name="image")
    # q_static_opts = {"ActivationSymmetric":True,
    #             "WeightSymmetric":True,
    #             "QuantizeBias": False}
    
    # q_linear_ops = list(QLinearOpsRegistry.keys())
    # qdq_ops = list(QDQRegistry.keys())
    # op_types_to_quantize = set(q_linear_ops + qdq_ops)
    # op_types_to_exclude = {"Mul", "Reshape", "Unsqueeze", "Squeeze"}
    # # Calibrate and quantize model
    # # Turn off model optimization during quantization
    # quantize_static(
    #     model_prep_path,
    #     output_model_path,
    #     calibration_data_reader=qdr,
    #     op_types_to_quantize=['Conv', 'Relu', 'MaxPool'],
    #     # quant_format=args.quant_format,
    #     # per_channel=args.per_channel,
    #     activation_type=QuantType.QInt8,
    #     weight_type=QuantType.QInt8,
    #     extra_options=q_static_opts
    # )
    
    # Load the ONNX model
    # model = onnx.load(output_model_path)
    # for node in model.graph.node:
    #     if "ScatterND" in node.name:
    #         del node.attribute[-1]

    # # Save the modified model
    # onnx.save(model, output_model_path)
    config = mtq.INT8_SMOOTHQUANT_CFG

    model = SuperPointTRT(max_num_keypoints=1024).cuda().eval()
    torch_dl = iter(torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True))
    
    def forward_loop(model):
        i = 0
        for batch in torch_dl:
            kpts0, scores0, desc0 = model(batch[0].cuda())
            print(kpts0.shape)
            normKpts0 = normalize_keypoints(kpts0, batch[0].shape[2], batch[0].shape[3])
            torch.save({
                "keypoints": normKpts0,
                "descriptors": desc0
            }, f"/home/dev/superpoint/sample{i}.pt")
            i += 1
            
            
    model = mtq.quantize(model, config, forward_loop)
    dynamic_axes = {
        "image": {2: "height", 3: "width"},
    }
    mtq.print_quant_summary(model)
    
    feats0, feats1 = model(image0[None]), model(image1[None])
    kpts0, scores0, desc0 = feats0
    kpts1, scores1, desc1 = feats1
    
    print(kpts0)
    print(kpts1)

    torch.onnx.export(
        model,
        image0[None].cuda(),
        output_model_path,
        operator_export_type=torch.onnx.OperatorExportTypes.ONNX,
        input_names=["image"],
        opset_version=17,
        output_names=["keypoints", "scores", "descriptors"],
        dynamic_axes=dynamic_axes,
    )


if __name__ == "__main__":
    main()