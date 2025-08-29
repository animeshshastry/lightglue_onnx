#pragma once

#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <onnxruntime_cxx_api.h>
#include "GeoNetOnnxRunner.hpp"
#include <cuda_runtime.h>
#include <mutex>
#include "TRTBase.hpp"

using namespace cv::cuda;
using namespace nvinfer1;

//======================================================================================================================

namespace cslam_trt {

    class GeoNetTRT : public GlobalDescriptorRunner
    {
    private:
        TRTLogger& logger = TRTLogger::getInstance();
		const Ort::MemoryInfo pinned{"CudaPinned", OrtDeviceAllocator, 0, OrtMemTypeCPUOutput};
        std::unique_ptr<IRuntime, Destroy<IRuntime>> runtime;
        std::unique_ptr<ICudaEngine, Destroy<ICudaEngine>> engine;
        std::unique_ptr<IExecutionContext, Destroy<IExecutionContext>> context;

        std::vector<void*> buffers;
		bool initialized = false;
        HostMem input {HostMem::AllocType::SHARED}, output  {HostMem::AllocType::SHARED}; 
		GpuMat cvtColorMat, floatMat, resizeMat;
		Stream stream{cudaStreamNonBlocking};


    public:
        explicit GeoNetTRT(const std::string model, int logLevel = 2);
        void compute_embedding(const cv::Mat& img, std::vector<float>& out);
    };
}

