#include "LightglueTRT.hpp"
#include <fstream>
#include <sstream>
#include <opencv2/cudaarithm.hpp>
#include <thread>
#include <filesystem>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

using namespace std;
using namespace nvinfer1;
using namespace cslam_trt;
namespace fs = std::filesystem;

//======================================================================================================================

/// Using unique_ptr with Destroy is optional, but beats calling destroy() for everything
/// Borrowed from the NVidia tutorial, nice C++ skills !

LightglueTRT::LightglueTRT(const std::string model, const std::string extractorType, int logLevel) : TRTRunner("Lightglue", model, logLevel, -1), extractorType(extractorType) {
    int total_bindings = engine->getNbIOTensors();
    std::string inTensor, outTensor;
    for (int i = 0, end = total_bindings; i < end; ++i) {
        auto const& name = engine->getIOTensorName(i);
        auto const& mode = engine->getTensorIOMode(name);
        auto dims = engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            inTensor = std::string(name);
            if (inTensor == "keypoints") {
                LOG_DEBUG("Binding keypoints " << dims.d[1] << "x" << dims.d[2])
                cuKpts = cuda::make_unique<float, true>(2 * dims.d[1] * dims.d[2]);
                context->setTensorAddress(name, cuKpts.get());
                numKeypoints = dims.d[1];
            } else {
                LOG_DEBUG("Binding descriptors " << dims.d[1] << "x" << dims.d[2])
                cuDescr = cuda::make_unique<float, true>(2 * dims.d[1] * dims.d[2]);
                context->setTensorAddress(name, cuDescr.get());
                numKeypoints = dims.d[1];
            }
        } else {
            outTensor = std::string(name);
            if (outTensor == "matches") {
                LOG_DEBUG("Binding matches " << numKeypoints)
                cuMatches = cuda::make_unique<int64_t, true>(3 * numKeypoints);
                context->setTensorAddress(name, cuMatches.get());
                matchesAlloc = std::make_unique<OutputAllocator>(3 * numKeypoints * sizeof(int64_t), cuMatches.get());
                context->setOutputAllocator(name, matchesAlloc.get());
            } else {
                LOG_DEBUG("Binding scores " << numKeypoints)
                cuScores = cuda::make_unique<float, true>(numKeypoints);
                context->setTensorAddress(name, cuScores.get());
                scoresAlloc = std::make_unique<OutputAllocator>(numKeypoints * sizeof(float), cuScores.get());
                context->setOutputAllocator(name, scoresAlloc.get());
            }
        }
    }

    // Very important, you must set batch size here, otherwise you get zero output !
}

std::vector<cv::DMatch> LightglueTRT::Matcher_Inference(const std::vector<cv::KeyPoint>& kpts0,
                                          const std::vector<cv::KeyPoint>& kpts1, const cv::Mat& desc0, const cv::Mat& desc1, float matchThresh) {

    const std::lock_guard<std::mutex> lock(inferenceLock);
    std::vector<float> descInput, kptsInput;
    std::vector<cv::DMatch> cvMatches;
    std::vector<int64_t> matches(numKeypoints * 3, 0); std::vector<float> scores(numKeypoints, 0);
    kptsInput.reserve(numKeypoints * 2 * ((extractorType == "sift")? 4 : 2));
    descInput.reserve(numKeypoints * 2 * desc0.cols);

    for(cv::KeyPoint kpt : kpts0) {
        kptsInput.push_back(kpt.pt.x);
        kptsInput.push_back(kpt.pt.y);
        if (extractorType == "sift") {
            kptsInput.push_back(kpt.size);
            kptsInput.push_back(kpt.angle);
        }
    }

    for(cv::KeyPoint kpt : kpts1) {
        kptsInput.push_back(kpt.pt.x);
        kptsInput.push_back(kpt.pt.y);
        if (extractorType == "sift") {
            kptsInput.push_back(kpt.size);
            kptsInput.push_back(kpt.angle);
        }
    }

    descInput.insert(descInput.end(), desc0.begin<float>(), desc0.end<float>());
    descInput.insert(descInput.end(), desc1.begin<float>(), desc1.end<float>());

    //std::cout << " submitting keypoints: " << kptsInput.size() << " and descriptors " <<  descInput.size() << std::endl;

    throwOnError(cudaMemcpyAsync(cuKpts.get(), kptsInput.data(), kptsInput.size() * sizeof(float), cudaMemcpyDefault, cuStream));
    throwOnError(cudaMemcpyAsync(cuDescr.get(), descInput.data(), descInput.size() * sizeof(float), cudaMemcpyDefault, cuStream));
// std::cout << " submitting image " << floatMat.rows << " " << floatMat.cols << " expecting " 
//     << InputNodeShapes_[0][1] << " " << InputNodeShapes_[0][2] << " " << InputNodeShapes_[0][3] <<" " << std::endl;

    if (!context->enqueueV3(cuStream)){
        throw std::runtime_error("Could not enqueue matcher task");
    }
    // std::cout << "Matches shape " << matchesAlloc->getOutputShape()[0] << " " << matchesAlloc->getOutputShape()[1] << std::endl;
    // load date from tensor
    throwOnError(cudaMemcpyAsync(matches.data(), cuMatches.get(), numKeypoints * sizeof(int64_t) * 3, cudaMemcpyDefault, cuStream));
    throwOnError(cudaMemcpyAsync(scores.data(), cuScores.get(), numKeypoints * sizeof(float), cudaMemcpyDefault, cuStream));
    throwOnError(cudaStreamSynchronize(cuStream));
    // get the good match
    auto numMatches = matchesAlloc->getOutputShape()[0];
    for (int i = 0; i < numMatches * 3; i += 3)
    {
        if (scores[i / 3] > matchThresh)
        {
            cvMatches.emplace_back(cv::DMatch(matches[i+1], matches[i+2], 0));
            //std::cout << "Matches and scores " << matches[i] << " " << matches[i+1] << " " << matches[i + 2] << " " << scores[i / 3] << std::endl;
        }
    }
    return cvMatches;

}
