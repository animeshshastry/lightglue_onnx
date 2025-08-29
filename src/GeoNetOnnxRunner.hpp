#pragma once

#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <cuda_runtime.h>
#include <mutex>

using namespace cv::cuda;

#define CUDA(x)				cudaCheckError((x), #x, __FILE__, __LINE__)

/**
 * Evaluates to true on success
 * @ingroup cudaError
 */
#define CUDA_SUCCESS(x)			(CUDA(x) == cudaSuccess)

/**
 * Evaluates to true on failure
 * @ingroup cudaError
 */
#define CUDA_FAILED(x)			(CUDA(x) != cudaSuccess)

/**
 * Return from the boolean function if CUDA call fails
 * @ingroup cudaError
 */
#define CUDA_VERIFY(x)			if(CUDA_FAILED(x))	return false;

/**
 * LOG_CUDA string.
 * @ingroup cudaError
 */
#define LOG_CUDA "[cuda]   "

inline cudaError_t cudaCheckError(cudaError_t retval, const char* txt, const char* file, int line )
{
#if !defined(CUDA_TRACE)
	if( retval == cudaSuccess)
		return cudaSuccess;
#endif

	if( retval != cudaSuccess )
	{
		printf(LOG_CUDA "   %s (error %u) (hex 0x%02X)\n", cudaGetErrorString(retval), retval, retval);
		printf(LOG_CUDA "   %s:%i\n", file, line);	
	}

	return retval;
}

namespace cslam_trt {



	class GlobalDescriptorRunner
    {
    	public:
			
			virtual void compute_embedding(const cv::Mat& img, std::vector<float>& out) { throw std::runtime_error("Abstract type -- please create imp"); };
	};
    class GeoNetOnnxRunner : public GlobalDescriptorRunner
    {
    private:
        
	    const Ort::MemoryInfo memory_info_cuda{"Cuda", OrtArenaAllocator, /*device_id*/0,
                                 OrtMemTypeDefault};
		const Ort::MemoryInfo pinned{"CudaPinned", OrtDeviceAllocator, 0, OrtMemTypeCPUOutput};
		Ort::Allocator gpu_allocator{nullptr};
		Ort::Env env;
		Ort::SessionOptions session_options;
		std::unique_ptr<Ort::Session> Session;
		Ort::AllocatorWithDefaultOptions allocator;
		OrtTensorRTProviderOptionsV2* tensorrt_options;

		std::vector<char *> InputNodeNames;
		std::vector<std::vector<int64_t>> InputNodeShapes_;
		std::vector<char *> OutputNodeNames;
		std::vector<std::vector<int64_t>> OutputNodeShapes_;

		bool initialized = false;
        HostMem input {HostMem::AllocType::SHARED}, output  {HostMem::AllocType::SHARED}; 
		GpuMat cvtColorMat, floatMat, resizeMat;
		Stream stream{cudaStreamNonBlocking};
		Ort::IoBinding binding{nullptr};

    public:
        explicit GeoNetOnnxRunner(const std::string model);
        ~GeoNetOnnxRunner();
        void compute_embedding(const cv::Mat& img, std::vector<float>& out);
    };
}
