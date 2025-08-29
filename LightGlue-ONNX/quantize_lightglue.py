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
from lightglue_onnx import LightGlue, SuperPointTRT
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
    output_model_path = "./weights/superpoint_lightglue_1024_quant.onnx"
    calibration_dataset_path = args.calibrate_dataset

    # model_prep_path = 'superpoint_prep.onnx'
    # Sample images for tracing
    image0, scales0 = load_image("./assets/DSC_0410.JPG")
    image1, scales1 = load_image("./assets/DSC_0411.JPG")
    image0 = rgb_to_grayscale(image0).cuda()
    image1 = rgb_to_grayscale(image1).cuda()
    
    train_dataset = tv.datasets.DatasetFolder(
        "/home/dev/superpoint/",
        loader=lambda file: torch.load(file, weights_only=True),
        extensions=[".pt"]
    )
    config = mtq.INT8_SMOOTHQUANT_CFG

    lightglue = LightGlue("superpoint").cuda().eval()
    torch_dl = iter(torch.utils.data.DataLoader(train_dataset, batch_size=2, shuffle=True))
    
    def forward_loop(model):
        i = 0
        for batch in torch_dl:
            model(batch[0]["keypoints"].squeeze(1),batch[0]["descriptors"].squeeze(1))
            i += 1
            
            
    model = mtq.quantize(lightglue, config, forward_loop)
    extractor = SuperPointTRT(max_num_keypoints=1024).cuda().eval()

    
    feats0, feats1 = extractor(image0[None]), extractor(image1[None])
    kpts0, scores0, desc0 = feats0

    kpts1, scores1, desc1 = feats1
    normKpts0 = normalize_keypoints(kpts0, image0.shape[1], image0.shape[2])
    normKpts1 = normalize_keypoints(kpts1, image1.shape[1], image1.shape[2])

    # print(kpts0.shape)
    kpts = torch.concat((normKpts0, normKpts1))
    desc = torch.concat((desc0, desc1))

    torch.onnx.export(
        lightglue,
        (kpts, desc),
        output_model_path,
        input_names=["keypoints", "descriptors"],
        output_names=["matches", "mscores"],
        opset_version=17,
        dynamic_axes= {
            "matches": {0: "num_matches0"},
            "mscores": {0: "num_matches0"},
        }
    )


if __name__ == "__main__":
    main()