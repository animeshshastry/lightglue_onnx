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

    class LightglueTRT: public TRTRunner
    {
    private:
       
		bool initialized = false;
        std::string extractorType = "superpoint";
        cuda::unique_ptr<float, true> cuKpts; cuda::unique_ptr<float, true> cuDescr; 
        cuda::unique_ptr<int64_t, true> cuMatches; cuda::unique_ptr<float, true> cuScores;
        std::unique_ptr<OutputAllocator> matchesAlloc {nullptr};
        std::unique_ptr<OutputAllocator> scoresAlloc {nullptr};
        float matchThresh = 0.0f;


    public:
        int numKeypoints;
        explicit LightglueTRT(const std::string model, const std::string extractorType = "superpoint", int logLevel = 2);
        std::vector<cv::DMatch> Matcher_Inference(const std::vector<cv::KeyPoint>& kpts0,
                                                   const std::vector<cv::KeyPoint>& kpts1, const cv::Mat& desc0, const cv::Mat& desc1, float matchThresh);
    };
}

