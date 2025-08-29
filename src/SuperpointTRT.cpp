#include "SuperpointTRT.hpp"
#include <fstream>
#include <sstream>
#include <opencv2/cudaarithm.hpp>
#include <thread>
#include <filesystem>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>
#include <future>

using namespace std;
using namespace nvinfer1;
using namespace cslam_trt;
namespace fs = std::filesystem;

//======================================================================================================================

/// Using unique_ptr with Destroy is optional, but beats calling destroy() for everything
/// Borrowed from the NVidia tutorial, nice C++ skills !

const int max_keypoints = 2048;

SuperpointTRT::SuperpointTRT(const std::string model, int logLevel) : TRTRunner("Superpoint", model, logLevel, -1)  {
    int total_bindings = engine->getNbIOTensors();
    std::string inTensor, outTensor;
    for (int i = 0, end = total_bindings; i < end; ++i) {
        auto const& name = engine->getIOTensorName(i);
        auto const& mode = engine->getTensorIOMode(name);
        auto dims = engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            inTensor = std::string(name);
            if (inTensor == "image") {
                context->setTensorAddress(name, normalized.cudaPtr());
            } else {
                context->setTensorAddress(name, fpMask.cudaPtr());
            }
        } else {
            outTensor = std::string(name);
            if (outTensor == "keypoints") {
                LOG_DEBUG("Binding keypoints " << dims.d[1] << "x" << dims.d[2])
                numKeypoints = dims.d[1];
                keypoints = cuda::make_unique<int64_t, true>((numKeypoints < 0? max_keypoints : numKeypoints) * dims.d[2]);
                context->setTensorAddress(name, keypoints.get());
                if (numKeypoints < 0) {
                    keypointsAlloc = std::make_unique<OutputAllocator>(max_keypoints * sizeof(float) * dims.d[2], keypoints.get());
                    context->setOutputAllocator(name, keypointsAlloc.get());
                }
            } else if (outTensor == "scores") {
                LOG_DEBUG("Binding scores " << dims.d[1])
                scores = cuda::make_unique<float, true>(dims.d[1] > 0? dims.d[1] : max_keypoints);
                context->setTensorAddress(name, scores.get());
                if (dims.d[1] < 0) {
                    scoresAlloc = std::make_unique<OutputAllocator>(max_keypoints * sizeof(float), scores.get());
                    context->setOutputAllocator(name, scoresAlloc.get());
                }
            } else {
                LOG_DEBUG("Binding descriptors " << dims.d[1] << "x" << dims.d[2])
                descriptors = cuda::make_unique<float, true>((dims.d[1] > 0? dims.d[1] : max_keypoints) * dims.d[2]);
                context->setTensorAddress(name, descriptors.get());
                numDescriptors = dims.d[2];
                if (dims.d[1] < 0) {
                    descAlloc = std::make_unique<OutputAllocator>(max_keypoints * sizeof(float) * dims.d[2], descriptors.get());
                    context->setOutputAllocator(name, descAlloc.get());
                }
            }

        }
    }
}

std::pair<std::vector<cv::KeyPoint>, cv::Mat> SuperpointTRT::Extractor_Inference(const cv::Mat &Image, const cv::Mat &inMask) {
    const std::lock_guard<std::mutex> lock(inferenceLock);

    if (!initialized) {
        inputImg.create(Image.size(), Image.type());
        inputMat = inputImg.createGpuMatHeader();
        normalized = cv::cuda::createContinuous(Image.size(), CV_32F);
        context->setTensorAddress("image", normalized.cudaPtr());
        inputMask.create(inMask.size(), inMask.type());
        maskMat = inputMask.createGpuMatHeader();
        fpMask = cv::cuda::createContinuous(inMask.size(), CV_32F);
        context->setTensorAddress("mask", fpMask.cudaPtr());
        initialized = true;
    }

    inputMat.upload(Image, stream);
    maskMat.upload(inMask, stream);
    if (Image.channels() > 1) {
        cv::cuda::cvtColor(inputImg, grayMat, cv::COLOR_BGR2GRAY, 1, stream);
        grayMat.convertTo(normalized, CV_32F, 1.0 / 255.0, stream);
    } else {
        inputMat.convertTo(normalized, CV_32F, 1.0 / 255.0, stream);
    }
    maskMat.convertTo(fpMask, CV_32F, stream);
    // std::cout << " submitting image " << floatMat.rows << " " << floatMat.cols << " expecting " 
    //     << InputNodeShapes_[0][1] << " " << InputNodeShapes_[0][2] << " " << InputNodeShapes_[0][3] <<" " << std::endl;

    if (!context->enqueueV3(cuStream)) {
        throw std::runtime_error("Could not enqueue Extractor image");
    }
    auto numKps = numKeypoints;
    if (numKeypoints < 0) {
        cudaStreamSynchronize(cuStream);
        numKps = descAlloc->getOutputShape()[1];
    } 

    std::vector<int64_t> keypointsH(numKps * 2, 0); std::vector<float> scoresH(numKps);
    std::vector<cv::KeyPoint> kptsOut;
    cv::Mat descOut(numKps, numDescriptors, CV_32F);

    throwOnError(cudaMemcpyAsync(keypointsH.data(), keypoints.get(), numKps * 2 * sizeof(int64_t), cudaMemcpyDefault, cuStream));
    throwOnError(cudaMemcpyAsync(scoresH.data(), scores.get(), numKps * sizeof(float), cudaMemcpyDefault, cuStream));
    throwOnError(cudaMemcpyAsync(descOut.data, descriptors.get(), numKps * numDescriptors * sizeof(float), cudaMemcpyDefault, cuStream));
    throwOnError(cudaStreamSynchronize(cuStream));
    
    for (size_t i = 0; i < keypointsH.size(); i += 2)
    {
        kptsOut.emplace_back(cv::KeyPoint(keypointsH[i], keypointsH[i + 1], 8.0, -1, scoresH[i / 2]));
    }
    return std::make_pair(std::move(kptsOut), descOut);

}
