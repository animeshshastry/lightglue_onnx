#pragma once

#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <onnxruntime_cxx_api.h>
#include <cuda_runtime.h>
#include <mutex>
#include "TRTBase.hpp"

using namespace cv::cuda;
using namespace nvinfer1;

//======================================================================================================================

namespace cslam_trt {

    class SuperpointTRT : public TRTRunner
    {
    private:

		bool initialized = false;
        HostMem inputImg {HostMem::SHARED}, inputMask {HostMem::SHARED};
		GpuMat normalized, grayMat, inputMat, fpMask, maskMat;
        cuda::unique_ptr<int64_t, true> keypoints;
        cuda::unique_ptr<float, true> scores; 
        cuda::unique_ptr<float, true> descriptors;
        std::unique_ptr<OutputAllocator> keypointsAlloc {nullptr};
        std::unique_ptr<OutputAllocator> scoresAlloc {nullptr};
        std::unique_ptr<OutputAllocator> descAlloc {nullptr};

    public:
        int numKeypoints, numDescriptors;
        explicit SuperpointTRT(const std::string model, int logLevel = 2);
        std::pair<std::vector<cv::KeyPoint>, cv::Mat> Extractor_Inference(const cv::Mat &Image, const cv::Mat &mask = cv::Mat());
    };
}

