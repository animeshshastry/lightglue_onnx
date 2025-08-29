import numpy
import onnxruntime
import os
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image
from lightglue_onnx.utils import load_image, rgb_to_grayscale


def _preprocess_images(images_folder: str, size_limit=0, model_path: str=None):
    """
    Loads a batch of images and preprocess them
    parameter images_folder: path to folder storing images
    parameter height: image height in pixels
    parameter width: image width in pixels
    parameter size_limit: number of images to load. Default is 0 which means all images are picked.
    return: list of matrices characterizing multiple images
    """
    folders = os.listdir(images_folder)
    data = list()
    unconcatenated_batch_data = []
    for folder in folders:
        image_names = os.listdir(images_folder + "/" + folder)
        if size_limit > 0 and len(image_names) >= size_limit:
            batch_filenames = [image_names[i] for i in range(size_limit)]
        else:
            batch_filenames = image_names

        mh = 50000
        mw = 50000
        for image_name in batch_filenames:
            print(image_name)
            image_filepath = images_folder + "/" + folder + "/" + image_name
            img, scale = load_image(image_filepath)
            input_data = rgb_to_grayscale(img)[None]
            unconcatenated_batch_data.append(input_data.numpy())
            h, w = input_data.shape[2:]
            mh = min(h, mh)
            mw = min(w, mw)
        # for i in range(0, len(unconcatenated_batch_data)):
        #     unconcatenated_batch_data[i] = unconcatenated_batch_data[i][:, :, :mh, :mw]
            
        # batch_data = numpy.concatenate(
        #     unconcatenated_batch_data
        # )
        # print(batch_data.shape)
        # data.append(batch_data)
        
    return unconcatenated_batch_data


class DataReader(CalibrationDataReader):
    def __init__(self, calibration_image_folder: str, model_path: str):
        self.enum_data = None

        # Use inference session to get input shape.
        session = onnxruntime.InferenceSession(model_path, None)
        
        # Convert image to input data
        self.nhwc_data_list = _preprocess_images(
            calibration_image_folder, size_limit=0, model_path = model_path
        )
        #h, w = self.nhwc_data_list.shape[2:]
        self.input_name = session.get_inputs()[0].name
        # self.shape_nam = None
        # self.width = w
        # self.height = h
        # self.datasize = len(self.nhwc_data_list)
        
    def get_next(self):
        if self.enum_data is None:
            self.enum_data = iter(
                [{self.input_name: nhwc_data} for nhwc_data in self.nhwc_data_list]
            )
        return next(self.enum_data, None)

    def rewind(self):
        self.enum_data = None