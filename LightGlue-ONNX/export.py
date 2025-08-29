import argparse
from typing import List
import os.path as osp

import torch
from torch.cuda import amp

from lightglue_onnx.aliked.aliked import ALIKED
from lightglue_onnx import DISK, LightGlue, SuperPointTRT, SIFT
from lightglue_onnx.end2end import normalize_keypoints
from lightglue_onnx.utils import load_image, rgb_to_grayscale
from onnxruntime.transformers.onnx_exporter import validate_onnx_model
import numpy as np
from onnxsim import simplify

from lightglue_onnx.aliked import deform_conv2d_onnx_exporter
deform_conv2d_onnx_exporter.register_deform_conv2d_onnx_op()

from lightglue_onnx.multi_head_attention import use_fused_multi_head_attention


from onnxruntime.transformers.benchmark_helper import create_onnxruntime_session
import onnx
from onnx import load_model, save_model, shape_inference
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference
from onnxruntime.transformers.float16 import convert_float_to_float16

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)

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
        choices=["superpoint", "disk", "aliked", "sift", "xfeat"],
        required=False,
        help="Type of feature extractor. Supported extractors are 'superpoint' and 'disk'. Defaults to 'superpoint'.",
    )
    
    parser.add_argument(
        "--aliked_model",
        type=str,
        default="aliked-n16rot",
        required=False,
        help="The model for aliked extractor.",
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
        "--end2end",
        action="store_true",
        help="Whether to export an end-to-end pipeline instead of individual models.",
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
    aliked_model="aliked-t16",
    # img0_path="assets/sacre_coeur1.jpg",
    # img1_path="assets/sacre_coeur2.jpg",

    img0_path="assets/DSC_0410.JPG",
    img1_path="assets/DSC_0411.JPG",
    
    end2end=False,
    dynamic=True,
    max_num_keypoints=1024,
):
    
    
    # Handle args
    if isinstance(img_size, List) and len(img_size) == 1:
        img_size = img_size[0]

    if extractor_path is not None and end2end:
        raise ValueError(
            "Extractor will be combined with LightGlue when exporting end-to-end model."
        )
    if extractor_path is None:
        extractor_path = f"weights/{extractor_type}.onnx"
        if max_num_keypoints is not None:
            extractor_path = extractor_path.replace(
                ".onnx", f"_{max_num_keypoints}.onnx"
            )

    if lightglue_path is None:
        lightglue_path = (
            f"weights/{extractor_type}_lightglue"
            f"{'_end2end' if end2end else ''}"
            ".onnx"
        )
        if max_num_keypoints is not None:
            lightglue_path = lightglue_path.replace(
                ".onnx", f"_{max_num_keypoints}.onnx"
            )


    # Sample images for tracing
    image0, scales0 = load_image(img0_path, resize=(680, 1024))
    image1, scales1 = load_image(img1_path, resize=(680, 1024))
    # Models
    extractor_type = extractor_type.lower()
    mask = torch.rand((1, 640, 480))
    if extractor_type == "superpoint":
        # SuperPoint works on grayscale images.
        image0 = rgb_to_grayscale(image0)
        image1 = rgb_to_grayscale(image1)
        extractor = torch.jit.script(SuperPointTRT(max_num_keypoints=max_num_keypoints).eval().cuda())
        lightglue = LightGlue(extractor_type).eval().cuda()
        image0 = image0.cuda()
        image1 = image1.cuda()
        mask = mask.cuda()
    elif extractor_type == "disk":
        extractor = DISK(max_num_keypoints=max_num_keypoints).eval()
        lightglue = LightGlue(extractor_type).eval()
    elif extractor_type == "aliked":
        extractor = ALIKED(
            model_name=aliked_model,
            device="cpu",
            top_k=max_num_keypoints
        )
        lightglue = LightGlue(aliked_model).eval()
    elif extractor_type == "sift":
        image0 = rgb_to_grayscale(image0)
        image1 = rgb_to_grayscale(image1)
        extractor = SIFT(max_num_keypoints=max_num_keypoints).eval()
        lightglue = LightGlue(extractor_type).eval()
    else:
        raise NotImplementedError(
            f"LightGlue has not been trained on {extractor_type} features."
        )

    # ONNX Export
    extractor = extractor
    lightglue = lightglue

    # Export Extractor
    dynamic_axes = {
        "image": {2: "height", 3: "width"},
        "mask": {2: "height", 3: "width"},
    }
    if extractor_type != "sift":
        # with torch.amp.autocast('cuda'):
        torch.onnx.export(
            extractor,
            (image0[None],mask[None]),
            #(torch.rand(1,1 if extractor_type == "superpoint" else 3,640,480),),
            extractor_path,
            input_names=["image", "mask"],
            opset_version=20,
            output_names=["keypoints", "scores", "descriptors"],
            dynamic_axes=dynamic_axes,
        )

    # Export LightGlue
    feats0, feats1 = (extractor(image0[None], mask[None]), extractor(image1[None], mask[None])) if extractor_type != "sift" else (extractor.extract(image0[None]), extractor.extract(image1[None]))
    kpts0, scores0, desc0 = feats0 if extractor_type != "sift" else (feats0["keypoints"],feats0["keypoint_scores"],feats0["descriptors"])
    kpts1, scores1, desc1 = feats1 if extractor_type != "sift" else (feats1["keypoints"],feats1["keypoint_scores"],feats1["descriptors"])
    kpts0 = normalize_keypoints(kpts0, image0.shape[1], image0.shape[2])
    kpts1 = normalize_keypoints(kpts1, image1.shape[1], image1.shape[2])
    if extractor_type == "sift":
        kpts0 = torch.cat(
            [kpts0] + [feats0[k].unsqueeze(-1) for k in ("scales", "oris")], -1
        )
        kpts1 = torch.cat(
            [kpts1] + [feats1[k].unsqueeze(-1) for k in ("scales", "oris")], -1
        )
        kpts0 = torch.concat((kpts0.squeeze(),torch.zeros((max_num_keypoints - kpts0.shape[1], kpts0.shape[2]))))[None]
        kpts1 = torch.concat((kpts1.squeeze(),torch.zeros((max_num_keypoints - kpts1.shape[1], kpts1.shape[2]))))[None]
        desc0 = torch.concat((desc0.squeeze(),torch.zeros((max_num_keypoints - desc0.shape[1], desc0.shape[2]))))[None]
        desc1 = torch.concat((desc1.squeeze(),torch.zeros((max_num_keypoints - desc1.shape[1], desc1.shape[2]))))[None]
    print(kpts0.shape)
    kpts = torch.concat((kpts0, kpts1))
    desc = torch.concat((desc0, desc1))
    
    out = lightglue(kpts,desc)
    print(out[0].shape)
    print(out)
    # print(kpts0)
    # print(kpts1)
    # print(np.hstack((kpts0[0][out[0].numpy()[:, 1]], kpts1[0][out[0].numpy()[:, 2]])))
    #with torch.amp.autocast('cuda'):
    model = torch.onnx.export(
        lightglue,
        (kpts, desc),
        lightglue_path,
        input_names=["keypoints", "descriptors"],
        output_names=["matches", "mscores"],
        opset_version=20,
        dynamo=True,
        optimize=True,
        dynamic_axes= {
            "matches": {0: "num_matches0"},
            "mscores": {0: "num_matches0"},
        }
    )
    model.optimize()
    model.save(lightglue_path)
    # model_simp, check = simplify(onnx.load_model(lightglue_path))
    # onnx.save_model(SymbolicShapeInference.infer_shapes(model_simp, auto_merge=True), lightglue_path)  # type: ignore
    # assert check, "Simplified ONNX model could not be validated"

    # print(validate_onnx_model(lightglue_path, {"keypoints": kpts.detach().cpu(), "descriptors": desc.detach().cpu()}, (out[0].detach().cpu(), out[1].detach().cpu()), False, False))
    

    test_session = create_onnxruntime_session(lightglue_path, True, enable_all_optimization=False)

    example_ort_outputs = test_session.run(None, {"keypoints": kpts.detach().cpu().numpy(), "descriptors": desc.detach().cpu().numpy()})
    print(len(example_ort_outputs[0]))
    print(example_ort_outputs)
    # model, check = simplify(load_model(extractor_path))
    # assert check, "Simplified ONNX model could not be validated"
    
    # print(model.graph.input)
    # print(model.graph.output)
    # #onnx.save_model(SymbolicShapeInference.infer_shapes(model, auto_merge=True), extractor_path)

if __name__ == "__main__":
    args = parse_args()
    export_onnx(**vars(args))
