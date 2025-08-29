#pragma once

#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <cuda_runtime.h>
#include <mutex>
#include "SuperpointTRT.hpp"
#include "LightglueTRT.hpp"

#include "transform.hpp"
#include "BaseOnnxRunner.hpp"
#include "Configuration.hpp"

using namespace cv::cuda;
namespace lightglue {

    class LightGlueOnnxRunner : public BaseFeatureMatchOnnxRunner
    {
    private:
        const unsigned int num_threads;
        Ort::MemoryInfo cuda_mem{"Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault};
        Ort::MemoryInfo cuda_pinned{"CudaPinned", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault};

        const Ort::MemoryInfo cpuOwnedMem = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeDefault);
        Ort::Env env0, env1;
        std::shared_ptr<cslam_trt::SuperpointTRT> TRTExtractor;
        std::shared_ptr<cslam_trt::LightglueTRT> TRTMatcher;

        Ort::SessionOptions session_options0, session_options1;
        std::unique_ptr<Ort::Session> ExtractorSession, MatcherSession;
        Ort::IoBinding extractor_binding{nullptr}, matcher_binding{nullptr};
        Ort::Value keypoints{nullptr}, descriptors{nullptr}, scores{nullptr};
        cv::Mat stackKP, stackDesc;
        Ort::AllocatorWithDefaultOptions allocator; Ort::Allocator matcherPinned {nullptr}, extractorPinned {nullptr};
        cv::Ptr<cv::SIFT> siftExtractor;
        std::vector<char *> ExtractorInputNodeNames;
        std::vector<std::vector<int64_t>> ExtractorInputNodeShapes_;
        std::vector<char *> ExtractorOutputNodeNames;
        std::vector<std::vector<int64_t>> ExtractorOutputNodeShapes_;

        std::vector<char *> MatcherInputNodeNames;
        std::vector<std::vector<int64_t>> MatcherInputNodeShapes_;
        std::vector<char *> MatcherOutputNodeNames;
        std::vector<std::vector<int64_t>> MatcherOutputNodeShapes_;

        float matchThresh = 0.0f;
        long long extractor_timer = 0.0f;
        long long matcher_timer = 0.0f;

        std::vector<float> scales = {1.0f, 1.0f};

        std::mutex matcher_mutex, extractor_mutex;
        Stream extractorStream{}, matcherStream{};
        HostMem extractBuff {HostMem::SHARED};
        OrtTensorRTProviderOptionsV2* tensorrt_options0, * tensorrt_options1;
        cv::Mat Extractor_PreProcess(const Configuration& cfg, const cv::Mat &Image, float &scale);
        std::vector<Ort::Value> Extractor_Inference(const Configuration& cfg, const cv::Mat &image);
        std::pair<std::vector<cv::KeyPoint>, cv::Mat> Extractor_PostProcess(const Configuration& cfg, std::vector<Ort::Value>& tensor);

        std::vector<cv::KeyPoint> Matcher_PreProcess(const std::vector<cv::KeyPoint>& kpts, cv::Size size);
        std::vector<Ort::Value> Matcher_Inference(const Configuration& cfg, const std::vector<cv::KeyPoint>& kpts0, const std::vector<cv::KeyPoint>& kpts1, const cv::Mat& desc0, const cv::Mat& desc1);
        std::vector<cv::DMatch> Matcher_PostProcess(const Configuration& cfg, std::vector<Ort::Value>& matchTensors);

    public:
        int64_t maxKeypoints = 1024;
        explicit LightGlueOnnxRunner(unsigned int num_threads = 1);
        ~LightGlueOnnxRunner();

        int InitOrtEnv(Configuration& cfg);
        void SetMatchThresh(float thresh);

        double GetTimer(std::string name);
        float GetMatchThresh();


        std::pair<std::vector<cv::KeyPoint>, std::vector<cv::KeyPoint>> Matcher_MatchesToKeypoints(const std::vector<cv::KeyPoint>& kpts0, 
            const std::vector<cv::KeyPoint>& kpts1, const std::vector<cv::DMatch>& matches);
        std::pair<std::vector<cv::KeyPoint>, cv::Mat> Extractor(const Configuration& cfg, const cv::Mat &srcImage, const cv::Mat &mask = cv::Mat(), float scale = 1.0);

        std::vector<cv::DMatch> Matcher(const Configuration& cfg, const std::vector<cv::KeyPoint>& kpts0,
                                                                                                        const std::vector<cv::KeyPoint>& kpts1, const cv::Mat& desc0, const cv::Mat& desc1,
                                                                                                        cv::Size size0, cv::Size size1);
        std::tuple<std::vector<cv::KeyPoint>, std::vector<cv::KeyPoint>, std::vector<cv::DMatch>> InferenceImage(const Configuration& cfg,
                                                                                    const cv::Mat &srcImage, const cv::Mat &destImage);
    };
}
