import argparse
from typing import List
import os.path as osp

import torch

from lightglue_onnx import DISK, LightGlue, LightGlueEnd2End, SuperPoint, SuperPointTRT, SuperpointOAK
from lightglue_onnx.end2end import normalize_keypoints
from lightglue_onnx.utils import load_image, rgb_to_grayscale
from onnxruntime.transformers.onnx_exporter import validate_onnx_model
from aliked_tensorrt.nets.aliked import ALIKED
from aliked_tensorrt.nets.padder import InputPadder
import zlib
import numpy as np

from aliked_tensorrt import deform_conv2d_onnx_exporter

deform_conv2d_onnx_exporter.register_deform_conv2d_onnx_op()
from onnxruntime.transformers.benchmark_helper import create_onnxruntime_session

from onnx import load_model, save_model, shape_inference
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--img_size",
        nargs="+",
        type=int,
        default=512,
        required=False,
        help="Sample image size for ONNX tracing. If a single integer is given, resize the longer side of the image to this value. Otherwise, please provide two integers (height width).",
    )
    parser.add_argument(
        "--extractor_type",
        type=str,
        default="superpoint",
        choices=["superpoint", "disk", "aliked"],
        required=False,
        help="Type of feature extractor. Supported extractors are 'superpoint' and 'disk'. Defaults to 'superpoint'.",
    )
    parser.add_argument(
        "--extractor_path",
        type=str,
        default=None,
        required=False,
        help="Path to save the feature extractor ONNX model.",
    )
    parser.add_argument(
        "--lightglue_path",
        type=str,
        default=None,
        required=False,
        help="Path to save the LightGlue ONNX model.",
    )

    parser.add_argument(
        "--dynamic", action="store_true", help="Whether to allow dynamic image sizes."
    )

    # Extractor-specific args:
    parser.add_argument(
        "--max_num_keypoints",
        type=int,
        default=1024,
        required=False,
        help="Maximum number of keypoints outputted by the extractor.",
    )

    return parser.parse_args()

@torch.no_grad
def export_onnx(
    img_size=512,
    extractor_type="superpoint",
    extractor_path=None,
    lightglue_path=None,
    # img0_path="assets/sacre_coeur1.jpg",
    # img1_path="assets/sacre_coeur2.jpg",

    img0_path="assets/DSC_0410.JPG",
    img1_path="assets/DSC_0411.JPG",
    
    dynamic=True,
    max_num_keypoints=1024,
):
    
    
    # Handle args
    if isinstance(img_size, List) and len(img_size) == 1:
        img_size = img_size[0]

    if extractor_path is None:
        extractor_path = f"weights/{extractor_type}.onnx"
        if max_num_keypoints is not None:
            extractor_path = extractor_path.replace(
                ".onnx", f"_{max_num_keypoints}.onnx"
            )


    # Sample images for tracing
    image0, scales0 = load_image(img0_path)
    image1, scales1 = load_image(img1_path)
    extractor = SuperpointOAK(max_num_keypoints=max_num_keypoints).eval()


    # ONNX Export
    extractor = extractor
    image0 = rgb_to_grayscale(image0)
    image1 = rgb_to_grayscale(image1)
    # Export Extractor
    dynamic_axes = {
        "image": {0:"batch", 2: "height", 3: "width"},
    }
    # export_options = torch.onnx.ExportOptions(dynamic_shapes=True)
    # torch.onnx.dynamo_export(extractor, 
    #                          (torch.rand(1,1 if extractor_type == "superpoint" else 3,640,480),), 
    #                          export_options=export_options).save(extractor_path)
    torch.onnx.export(
        extractor,
        (torch.rand(1,1,200,320),),
        extractor_path,
        operator_export_type=torch.onnx.OperatorExportTypes.ONNX,
        input_names=["image"],
        output_names=["keypoints", "scores", "descriptors"],
        opset_version=17,
    )
    # Export LightGlue
    feats0, feats1 = extractor(image0[None]), extractor(image1[None])
    kpts0, scores0, desc0 = feats0

    kpts1, scores1, desc1 = feats1
    normKpts0 = normalize_keypoints(kpts0, image0.shape[1], image0.shape[2])
    normKpts1 = normalize_keypoints(kpts1, image1.shape[1], image1.shape[2])

    # print(kpts0.shape)
    kpts = torch.concat((normKpts0, normKpts1))
    desc = torch.concat((desc0, desc1))
    
    print(normKpts0)
    print(normKpts1)
    # print(np.hstack((kpts0[0][out[0].numpy()[:, 1]], kpts1[0][out[0].numpy()[:, 2]])))

if __name__ == "__main__":
    args = parse_args()
    export_onnx(**vars(args))
