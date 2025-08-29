#include "LightGlueOnnxRunner.hpp"
#include <filesystem>
#include <array>
#include "span.hpp"
#include <algorithm>
#include <cstdlib>
#include "ament_index_cpp/get_package_share_directory.hpp"
#include <cstdlib>

using namespace lightglue;
namespace fs = std::filesystem;

const std::vector<const char*> option_keys = {
    "trt_dla_enable",
    "trt_dla_core",
    "trt_max_workspace_size",
    "trt_min_subgraph_size",
    "trt_fp16_enable",
    "trt_detailed_build_log",
    // below options are strongly recommended !
    "trt_engine_cache_enable",
    "trt_engine_cache_path",
    "trt_timing_cache_enable",
    "trt_timing_cache_path",
};

int LightGlueOnnxRunner::InitOrtEnv(Configuration& cfg)
{
    std::cout << "< - * -------- INITIAL Lightglue / Superpoint ENV START -------- * ->" << std::endl;
    try
    {
        auto shareDir = fs::path(ament_index_cpp::get_package_share_directory("lightglue_onnx"));
        fs::path genEngineScript = fs::absolute(shareDir / "assets/generate_engines.sh");

       const auto& api = Ort::GetApi();
       auto model_dir = fs::path(cfg.lightgluePath).parent_path();
        auto engine_dir = model_dir / "trt_engines";
        fs::create_directory(engine_dir);

        const std::vector<const char*> trt_config = {
            cfg.buildWithDLA? "1":"0", 
            cfg.dlaCore.c_str(), 
            "2147483648", 
            "3", "1",
            cfg.verboseTrTLog? "1": "0",
            "1",
            engine_dir.c_str(), // can be same as the engine cache folder
            "1",
            engine_dir.c_str(), // can be same as the engine cache folder
        };
        if (cfg.extractorType != "sift") {
            auto extractor_path = cfg.extractorPath;
            bool fixedDims = (cfg.extractorImageDims.width > 0 && cfg.extractorImageDims.height > 0);
            if (cfg.extractorUseTrt && fixedDims) {
                std::ostringstream suffix; suffix << "image:1x1x" << cfg.extractorImageDims.height << "x" << cfg.extractorImageDims.width << ",mask:1x1x" << cfg.extractorImageDims.height << "x" << cfg.extractorImageDims.width << ".engine";
                auto engine = engine_dir / fs::path(extractor_path).stem().concat(suffix.str());
            //   if (!fs::exists(engine)) {
                    std::cout << "[INFO] Missing existing Superpoint TRT engine that matches image dimensions -- building now" << std::endl;
                    std::ostringstream cmd; cmd << "cd " << model_dir << " && " << genEngineScript << " " << fs::absolute(extractor_path) << " --shapes=image:1x1x" << cfg.extractorImageDims.height << "x" << cfg.extractorImageDims.width << ",mask:1x1x" << cfg.extractorImageDims.height << "x" << cfg.extractorImageDims.width;
                    if (system(cmd.str().c_str()) == 0) { //Success
                        std::cout << "[INFO] Sucessfully built engine -- using it" << std::endl;
                    } else {
                        std::cout << "[ERROR] Could not build engine -- falling back to ONNXRuntime" << std::endl;
                    }
                // } else {
                //     std::cout << "[INFO] Found existing Superpoint TRT engine that matches image dimensions" << std::endl;
                // }
                TRTExtractor = std::make_shared<cslam_trt::SuperpointTRT>(engine , 3);
            } 
            if (!cfg.extractorUseTrt) {
                env0 = Ort::Env(ORT_LOGGING_LEVEL_VERBOSE, "LightGlueOnnxRunner Extractor");
                
                session_options0 = Ort::SessionOptions();
                //session_options0.SetLogSeverityLevel(1);
                session_options0.SetInterOpNumThreads(2);
                session_options0.SetIntraOpNumThreads(2);
                session_options0.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

                std::cout << "[INFO] OrtSessionOptions Append CUDAExecutionProvider" << std::endl;
                OrtCUDAProviderOptions cuda_options{};    

                cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
                cuda_options.gpu_mem_limit = 0;
                cuda_options.arena_extend_strategy = 1;     
                cuda_options.do_copy_in_default_stream = 1; 
                cuda_options.has_user_compute_stream = 1;
                cuda_options.user_compute_stream = extractorStream.cudaPtr();
                

                Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&tensorrt_options0));
                Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(tensorrt_options0,
                                                    option_keys.data(), trt_config.data(), option_keys.size()));
                Ort::ThrowOnError(api.UpdateTensorRTProviderOptionsWithValue(tensorrt_options0, "user_compute_stream", extractorStream.cudaPtr()));
                session_options0.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
                session_options0.AppendExecutionProvider_TensorRT_V2(*tensorrt_options0);
                // auto embedded_engine = fs::path(extractor_path).replace_filename(
                //     fs::path(extractor_path).stem().concat("_embedded").concat(img_dims).concat(".onnx")); 
                // if (fs::exists(embedded_engine)) {
                //     extractor_path = embedded_engine;
                // }
                
                std::cout << "Loading model " << extractor_path << std::endl;
                session_options0.AppendExecutionProvider_CUDA(cuda_options);
                ExtractorSession = std::make_unique<Ort::Session>(env0, extractor_path.c_str(), session_options0);
                extractor_binding = Ort::IoBinding(*ExtractorSession.get());

                // Initial Extractor
                size_t numInputNodes = ExtractorSession->GetInputCount();
                ExtractorInputNodeNames.reserve(numInputNodes);
                for (size_t i = 0; i < numInputNodes; i++)
                {
                    ExtractorInputNodeNames.emplace_back(strdup(ExtractorSession->GetInputNameAllocated(i, allocator).get()));
                    ExtractorInputNodeShapes_.emplace_back(ExtractorSession->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
                }

                size_t numOutputNodes = ExtractorSession->GetOutputCount();
                ExtractorOutputNodeNames.reserve(numOutputNodes);
                for (size_t i = 0; i < numOutputNodes; i++)
                {
                    ExtractorOutputNodeNames.emplace_back(strdup(ExtractorSession->GetOutputNameAllocated(i, allocator).get()));
                    ExtractorOutputNodeShapes_.emplace_back(ExtractorSession->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
                }

                numInputNodes = 0;
                numOutputNodes = 0;

                extractorPinned = Ort::Allocator(*ExtractorSession.get(), cuda_pinned);


                maxKeypoints = ExtractorOutputNodeShapes_[0][1];
                keypoints = Ort::Value::CreateTensor<int64_t>(extractorPinned,  
                            ExtractorOutputNodeShapes_[0].data(), ExtractorOutputNodeShapes_[0].size());
                scores = Ort::Value::CreateTensor<float>(extractorPinned, 
                            ExtractorOutputNodeShapes_[1].data(), ExtractorOutputNodeShapes_[1].size());
                descriptors = Ort::Value::CreateTensor<float>(extractorPinned,  
                            ExtractorOutputNodeShapes_[2].data(), ExtractorOutputNodeShapes_[2].size());

                std::cout << "Bound output shapes keypoints: " << ExtractorOutputNodeShapes_[0][0] << " " << ExtractorOutputNodeShapes_[0][1] << " " << ExtractorOutputNodeShapes_[0][2] << std::endl;
                std::cout << "Bound output shapes scores: " << ExtractorOutputNodeShapes_[1][0] << " " << ExtractorOutputNodeShapes_[1][1]<< std::endl;
                std::cout << "Bound output shapes descriptors: " << ExtractorOutputNodeShapes_[2][0] << " " << ExtractorOutputNodeShapes_[2][1] << " " << ExtractorOutputNodeShapes_[2][2]<< std::endl;

                extractor_binding.BindOutput("keypoints", keypoints);
                extractor_binding.BindOutput("scores", scores); 
                extractor_binding.BindOutput("descriptors", descriptors);
            }
        } else {
            siftExtractor = cv::SIFT::create(1024, 4);
            maxKeypoints = 1024;
        }

        auto matcher_path = cfg.lightgluePath;
        if (cfg.matcherUseTrt) {
          TRTMatcher = std::make_shared<cslam_trt::LightglueTRT>(
            engine_dir / fs::path(matcher_path).stem().concat(".engine"), cfg.extractorType, 3);
          maxKeypoints = TRTMatcher->numKeypoints;
        } else {
            env1 = Ort::Env(ORT_LOGGING_LEVEL_VERBOSE, "LightGlueOnnxRunner Matcher");

            session_options1 = Ort::SessionOptions();
            //session_options1.SetLogSeverityLevel(1);
            session_options1.SetInterOpNumThreads(2);
            session_options1.SetIntraOpNumThreads(2);
            session_options1.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

            OrtCUDAProviderOptions cuda_options1{};    

            cuda_options1.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
            cuda_options1.gpu_mem_limit = 0;
            cuda_options1.arena_extend_strategy = 1;     
            cuda_options1.do_copy_in_default_stream = 1; 
            cuda_options1.has_user_compute_stream = 1;
            cuda_options1.user_compute_stream = matcherStream.cudaPtr();

            Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&tensorrt_options1));
            Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(tensorrt_options1,
                                                            option_keys.data(), trt_config.data(), option_keys.size()));
            //Ort::ThrowOnError(api.UpdateTensorRTProviderOptionsWithValue(tensorrt_options1, "user_compute_stream", matcherStream.cudaPtr()));
            session_options1.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
            session_options1.AppendExecutionProvider_TensorRT_V2(*tensorrt_options1);
            auto embedded_engine = fs::path(matcher_path).replace_filename(
                fs::path(matcher_path).stem().concat("_embedded.onnx"));
            if (fs::exists(embedded_engine)) {
                matcher_path = embedded_engine;
            }
            
            std::cout << "Loading model " << matcher_path << std::endl;

            session_options1.AppendExecutionProvider_CUDA(cuda_options1);
            MatcherSession = std::make_unique<Ort::Session>(env1, matcher_path.c_str(), session_options1);
            matcher_binding = Ort::IoBinding(*MatcherSession.get());



            // Initial Matcher
            size_t numInputNodes = MatcherSession->GetInputCount();
            MatcherInputNodeNames.reserve(numInputNodes);
            for (size_t i = 0; i < numInputNodes; i++)
            {
                MatcherInputNodeNames.emplace_back(strdup(MatcherSession->GetInputNameAllocated(i, allocator).get()));
                MatcherInputNodeShapes_.emplace_back(MatcherSession->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
            }

            size_t numOutputNodes = MatcherSession->GetOutputCount();
            MatcherOutputNodeNames.reserve(numOutputNodes);
            for (size_t i = 0; i < numOutputNodes; i++)
            {
                MatcherOutputNodeNames.emplace_back(strdup(MatcherSession->GetOutputNameAllocated(i, allocator).get()));
                MatcherOutputNodeShapes_.emplace_back(MatcherSession->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
            }
            matcherPinned = Ort::Allocator(*MatcherSession.get(), cuda_pinned);
        }
        std::cout << "[INFO] ONNXRuntime environment created successfully." << std::endl;

    }
    catch (const std::exception &ex)
    {
        std::cerr << "[ERROR] ONNXRuntime environment created failed : " << ex.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

cv::Mat LightGlueOnnxRunner::Extractor_PreProcess(const Configuration& cfg, const cv::Mat &Image, float &scale)
{
    scale = 1.0;
    cv::Mat grayMat = Image.clone();
    cv::Mat normalized {Image.size(), CV_32F};
    if (Image.channels() > 1) {
        cv::cvtColor(Image, grayMat, cv::COLOR_BGR2GRAY, 1);
    } 
    grayMat.convertTo(normalized, CV_32F, 1.0 / 255.0);
    
    return normalized;
}


std::vector<Ort::Value> LightGlueOnnxRunner::Extractor_Inference(const Configuration& cfg, const cv::Mat &image)
{

    extractor_binding.ClearBoundInputs();
    ExtractorInputNodeShapes_[0] = {1, 1, image.size().height, image.size().width};
    extractor_binding.BindInput("image", Ort::Value::CreateTensor<float>(
        cpuOwnedMem, (float *) image.data, image.size().area() * sizeof(float),
        ExtractorInputNodeShapes_[0].data(), ExtractorInputNodeShapes_[0].size()));

    extractor_binding.SynchronizeInputs();
    auto time_start = std::chrono::high_resolution_clock::now();
    ExtractorSession->Run(Ort::RunOptions{nullptr}, extractor_binding);
                    
    auto time_end = std::chrono::high_resolution_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    extractor_timer += diff;
    extractor_binding.SynchronizeOutputs();
    return std::vector<Ort::Value>();
}

std::pair<std::vector<cv::KeyPoint>, cv::Mat> LightGlueOnnxRunner::Extractor_PostProcess(const Configuration& cfg, std::vector<Ort::Value>& tensor)
{
    int descriptorDims = (cfg.extractorType == "superpoint")? 256 : 128;
    tcb::span kpts{keypoints.GetTensorData<int64_t>(), maxKeypoints * 2};
    tcb::span scrs{scores.GetTensorData<float>(), maxKeypoints};
    float *desc = (float *)descriptors.GetTensorMutableData<void>();

    // Process kpts and descriptors
    std::vector<cv::KeyPoint> kpts_f;
    kpts_f.reserve(maxKeypoints);
    for (size_t i = 0; i < kpts.size(); i += 2)
    {
        kpts_f.emplace_back(cv::KeyPoint(kpts[i], kpts[i + 1], 8.0, -1, scrs[i / 2]));
    }

    const cv::Mat descriptorsMat(maxKeypoints, descriptorDims, CV_32F, (void *) desc);
    return std::make_pair<std::vector<cv::KeyPoint>, cv::Mat>(std::move(kpts_f), descriptorsMat.clone());

}

std::vector<cv::KeyPoint> LightGlueOnnxRunner::Matcher_PreProcess(const std::vector<cv::KeyPoint>& kpts, cv::Size size)
{
    auto w = size.width, h = size.height;
    cv::Point2f shift(static_cast<float>(w) / 2, static_cast<float>(h) / 2);
    float scale = static_cast<float>((std::max)(w, h)) / 2;

    std::vector<cv::KeyPoint> normalizedKpts;
    normalizedKpts.reserve(kpts.size());
    for (const cv::KeyPoint &kpt : kpts)
    {
        cv::Point2f normalizedKpt = (kpt.pt - shift) / scale;
        normalizedKpts.emplace_back(cv::KeyPoint(normalizedKpt, kpt.size, kpt.angle, kpt.response, kpt.octave));
    }

    return normalizedKpts;
}

std::vector<Ort::Value> LightGlueOnnxRunner::Matcher_Inference(const Configuration& cfg, const std::vector<cv::KeyPoint>& kpts0,
                                                   const std::vector<cv::KeyPoint>& kpts1, const cv::Mat& desc0, const cv::Mat& desc1)
{
    matcher_binding.ClearBoundInputs();
    matcher_binding.ClearBoundOutputs();
    matcher_binding.BindOutput("matches", cpuOwnedMem);
    matcher_binding.BindOutput("mscores", cpuOwnedMem);
    std::vector<float> descInput, kptsInput;
    int descriptorDims = desc0.cols;
    kptsInput.reserve(kpts0.size() * 2 * ((cfg.extractorType == "sift")? 4 : 2));
    descInput.reserve(kpts0.size() * 2 * descriptorDims);
    MatcherInputNodeShapes_[0] = {2, (signed long) kpts0.size(), ((cfg.extractorType == "sift")? 4 : 2)};
    MatcherInputNodeShapes_[1] = {2, (signed long) kpts0.size(), descriptorDims};
   for(cv::KeyPoint kpt : kpts0) {
        kptsInput.push_back(kpt.pt.x);
        kptsInput.push_back(kpt.pt.y);
        if (cfg.extractorType == "sift") {
            kptsInput.push_back(kpt.size);
            kptsInput.push_back(kpt.angle);
        }
    }
    //Pad keypoints up to max
    for (int i = kpts0.size(); i < maxKeypoints; i++) {
        kptsInput.push_back(0.0);
        kptsInput.push_back(0.0);
        if (cfg.extractorType == "sift") {
            kptsInput.push_back(0.0);
            kptsInput.push_back(0.0);
        }
    }

    for(cv::KeyPoint kpt : kpts1) {
        kptsInput.push_back(kpt.pt.x);
        kptsInput.push_back(kpt.pt.y);
        if (cfg.extractorType == "sift") {
            kptsInput.push_back(kpt.size);
            kptsInput.push_back(kpt.angle);
        }
    }
    //Pad keypoints up to max
    for (int i = kpts1.size(); i < maxKeypoints; i++) {
        kptsInput.push_back(0.0);
        kptsInput.push_back(0.0);
        if (cfg.extractorType == "sift") {
            kptsInput.push_back(0.0);
            kptsInput.push_back(0.0);
        }
    }

    descInput.insert(descInput.end(), desc0.begin<float>(), desc0.end<float>());
    //Pad descriptors up to max
    for (int i = kpts0.size(); i < maxKeypoints; i++) {
        for (int k = 0; k < desc0.cols; k++) {
            descInput.push_back(0.0);
        }
    }

    descInput.insert(descInput.end(), desc1.begin<float>(), desc1.end<float>());
    //Pad descriptors up to max
    for (int i = kpts1.size(); i < maxKeypoints; i++) {
        for (int k = 0; k < desc0.cols; k++) {
            descInput.push_back(0.0);
        }
    }
    
    matcher_binding.BindInput("keypoints", Ort::Value::CreateTensor<float>(cpuOwnedMem, (float *) kptsInput.data(), kptsInput.size() * sizeof(float), 
                MatcherInputNodeShapes_[0].data(), MatcherInputNodeShapes_[0].size()));
    matcher_binding.BindInput("descriptors", Ort::Value::CreateTensor<float>(cpuOwnedMem, (float *) descInput.data(), descInput.size() * sizeof(float), 
                MatcherInputNodeShapes_[1].data(), MatcherInputNodeShapes_[1].size()));

    auto time_start = std::chrono::high_resolution_clock::now();
    matcher_binding.SynchronizeInputs();
    MatcherSession->Run(Ort::RunOptions{nullptr}, matcher_binding);
    //kptsInput.clear();  descInput.clear();
    matcher_binding.SynchronizeOutputs();
    auto time_end = std::chrono::high_resolution_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    matcher_timer += diff;
    return matcher_binding.GetOutputValues();

}

std::pair<std::vector<cv::KeyPoint>, std::vector<cv::KeyPoint>> LightGlueOnnxRunner::Matcher_MatchesToKeypoints(const std::vector<cv::KeyPoint>& kpts0, 
    const std::vector<cv::KeyPoint>& kpts1, const std::vector<cv::DMatch>& matches)
{
    // Process kpts0 and kpts1
    std::vector<cv::KeyPoint> kpts0_f, kpts1_f;
    kpts0_f.reserve(kpts0.size());
    kpts1_f.reserve(kpts1.size());
    for (size_t i = 0; i < kpts0.size(); i++)
    {
        kpts0_f.emplace_back(cv::KeyPoint(
            (kpts0[i].pt.x + 0.5) / scales[0] - 0.5, (kpts0[i].pt.y + 0.5) / scales[0] - 0.5, kpts0[i].angle, kpts0[i].response));
    }
    for (size_t i = 0; i < kpts1.size(); i++)
    {
        kpts1_f.emplace_back(cv::KeyPoint(
            (kpts1[i].pt.x + 0.5) / scales[1] - 0.5, (kpts1[i].pt.y + 0.5) / scales[1] - 0.5, kpts1[i].angle, kpts1[i].response));
    }

    // get the good match
    std::vector<cv::KeyPoint> m_kpts0, m_kpts1;
    m_kpts0.reserve(matches.size());
    m_kpts1.reserve(matches.size());

        for (size_t i = 0; i < matches.size(); i++)
        {
            m_kpts0.emplace_back(kpts0_f[matches[i].queryIdx]);
            m_kpts1.emplace_back(kpts1_f[matches[i].trainIdx]);
        }

    return std::make_pair<std::vector<cv::KeyPoint>, std::vector<cv::KeyPoint>>(std::move(m_kpts0), std::move(m_kpts1));
}

std::vector<cv::DMatch> LightGlueOnnxRunner::Matcher_PostProcess(const Configuration& cfg, std::vector<Ort::Value>& matchTensors)
{
    std::vector<cv::DMatch> cvMatches;
    // load date from tensor
    std::vector<int64_t> matches_Shape = matchTensors[0].GetTensorTypeAndShapeInfo().GetShape();
    // std::cout << "Matches " << matches_Shape[0] << std::endl;
    tcb::span matches {matchTensors[0].GetTensorMutableData<int64_t>(), matches_Shape[0] * 3};
    tcb::span scores {matchTensors[1].GetTensorMutableData<float>(), matches_Shape[0]};

    // get the good match
    for (size_t i = 0; i < matches.size(); i += 3)
    {
        if (scores[i / 3] > this->matchThresh)
        {
            cvMatches.emplace_back(cv::DMatch(matches[i+1], matches[i+2], 0));
            //std::cout << "Matches and scores " << matches[i] << " " << matches[i+1] << " " << matches[i + 2] << " " << scores[i / 3] << std::endl;
        }
    }

    return cvMatches;
}

std::pair<std::vector<cv::KeyPoint>, cv::Mat> LightGlueOnnxRunner::Extractor(const Configuration& cfg, const cv::Mat &srcImage, const cv::Mat &mask, float scale)
{
    if (srcImage.empty())
    {
        throw "[ERROR] ImageEmptyError ";
    }
    // Extract Keypoints
    const std::lock_guard<std::mutex> lock(extractor_mutex);
    if (cfg.extractorType == "sift") {
        cv::Mat outDesc, grayMat;
        std::vector<cv::KeyPoint> outKpts;
        if (srcImage.channels() > 1) {
            cv::cvtColor(srcImage, grayMat, cv::COLOR_BGR2GRAY, 1);
        } else {
            grayMat = srcImage;
        }
        siftExtractor->detectAndCompute(grayMat, mask, outKpts, outDesc);
		for(int i=0; i<outDesc.rows; ++i)
		{
			// By taking the L1 norm, followed by the square-root, we have
			// already L2 normalized the feature vector and further normalization
			// is not needed.
			outDesc.row(i) = outDesc.row(i) / cv::sum(outDesc.row(i))[0];
			cv::sqrt(outDesc.row(i), outDesc.row(i));
		}
        
        return std::make_pair(outKpts, outDesc);
    }

    if (cfg.extractorUseTrt) {
        scale = 1.0;
        return TRTExtractor->Extractor_Inference(srcImage, mask.empty()? cv::Mat::ones(srcImage.rows, srcImage.cols, CV_32F) : mask);
    }
    auto src = Extractor_PreProcess(cfg, srcImage, scale);


    auto kps = Extractor_Inference(cfg, src);
    return Extractor_PostProcess(cfg, kps);
}

std::vector<cv::DMatch> LightGlueOnnxRunner::Matcher(const Configuration& cfg, const std::vector<cv::KeyPoint>& kpts0,
                                                                                                   const std::vector<cv::KeyPoint>& kpts1, const cv::Mat& desc0, const cv::Mat& desc1,
                                                                                                   cv::Size size0, cv::Size size1)
{
    auto normalized0 = Matcher_PreProcess(kpts0, size0);
    auto normalized1 = Matcher_PreProcess(kpts1, size1);
    {
        const std::lock_guard<std::mutex> lock(matcher_mutex);
        if (cfg.matcherUseTrt) {
            return TRTMatcher->Matcher_Inference(normalized0, normalized1, desc0, desc1, cfg.threshold);
        }
        auto matches = Matcher_Inference(cfg, normalized0, normalized1, desc0, desc1);
        return Matcher_PostProcess(cfg, matches);
    }

}

std::tuple<std::vector<cv::KeyPoint>, std::vector<cv::KeyPoint>, std::vector<cv::DMatch>> LightGlueOnnxRunner::InferenceImage(const Configuration& cfg,
                                                                                                          const cv::Mat &src, const cv::Mat &dest)
{
    std::cout << "< - * -------- INFERENCEIMAGE START -------- * ->" << std::endl;
    // Extract Keypoints
    std::cout << "[INFO] => testing " << cfg.extractorType << std::endl;
    std::cout << "[INFO] => Extractor srcImage" << std::endl;
    auto src_extract = Extractor(cfg, src, cv::Mat(), scales[0]);
    std::cout << "[INFO] => Extractor srcImage got " << src_extract.first.size() << " keypoints" << std::endl;
    std::cout << "[INFO] => srcImage ex keypoints " << src_extract.first[0].pt.x << " " << src_extract.first[0].pt.y << " " <<
        src_extract.first[1].pt.x << " " << src_extract.first[1].pt.y << " " << src_extract.first[2].pt.x << " " << src_extract.first[2].pt.y << " " << std::endl;
    std::cout << "[INFO] => Extractor srcImage got " << src_extract.second.rows << " descriptors" << std::endl;
    std::cout << "[INFO] => srcImage ex descriptors " << src_extract.second.at<float>(0,0) << " " << src_extract.second.at<float>(0,1) << " " <<
        src_extract.second.at<float>(0,2)  << " " << src_extract.second.at<float>(1,0) << " " << src_extract.second.at<float>(1,1) << " " << src_extract.second.at<float>(1,2) << " " << std::endl;

    std::cout << "[INFO] => Extractor destImage" << std::endl;
    auto dest_extract = Extractor(cfg, dest, cv::Mat(), scales[1]);

    std::cout << "[INFO] => Extractor destImg got " << dest_extract.first.size() << " keypoints" << std::endl;
    std::cout << "[INFO] => destImage ex keypoints " << dest_extract.first[15].pt.x << " " << dest_extract.first[15].pt.y << " " <<
        dest_extract.first[22].pt.x << " " << dest_extract.first[22].pt.y << " " << dest_extract.first[86].pt.x << " " << dest_extract.first[86].pt.y << " " << std::endl;
    std::cout << "[INFO] => Extractor destImg got " << dest_extract.second.rows << " descriptors" << std::endl;
    std::cout << "[INFO] => destImg ex descriptors " << dest_extract.second.at<float>(0,0) << " " << dest_extract.second.at<float>(0,1) << " " <<
        dest_extract.second.at<float>(0,2)  << " " << dest_extract.second.at<float>(1,0) << " " << dest_extract.second.at<float>(1,1) << " " << dest_extract.second.at<float>(1,2) << " " << std::endl;

    std::cout << "[INFO] => Matcher" << std::endl;
    auto matches = Matcher(cfg, src_extract.first, dest_extract.first, src_extract.second, dest_extract.second, src.size(), dest.size());

    
    std::cout << "[INFO] => Got " << matches.size() << " examples: (" << matches[0].queryIdx << "," << matches[0].trainIdx << ") (" << matches[1].queryIdx << "," << matches[1].trainIdx << ") ("
     << matches[2].trainIdx << "," << matches[2].trainIdx << ")" << std::endl;

    

    return std::make_tuple(src_extract.first, dest_extract.first, matches);
}

float LightGlueOnnxRunner::GetMatchThresh()
{
    return this->matchThresh;
}

void LightGlueOnnxRunner::SetMatchThresh(float thresh)
{
    this->matchThresh = thresh;
}

double LightGlueOnnxRunner::GetTimer(std::string name)
{
    if (name == "extractor")
    {
        return this->extractor_timer;
    }
    else
    {
        return this->matcher_timer;
    }
}

LightGlueOnnxRunner::LightGlueOnnxRunner(unsigned int threads) : num_threads(threads)
{
}

LightGlueOnnxRunner::~LightGlueOnnxRunner()
{

}
