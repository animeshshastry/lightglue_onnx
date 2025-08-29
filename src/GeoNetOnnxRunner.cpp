
#include "GeoNetOnnxRunner.hpp"
#include <filesystem>
#include <opencv2/cudaarithm.hpp>
#include <thread>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

using namespace cslam_trt;
using namespace cv::cuda;
namespace fs = std::filesystem;
static const cv::Size COS_RESIZE {224, 224};

GeoNetOnnxRunner::GeoNetOnnxRunner(const std::string model) {

    const auto& api = Ort::GetApi();

    env = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "LightGlueOnnxRunner Extractor");

    session_options = Ort::SessionOptions();
    //session_options0.SetLogSeverityLevel(1);
    session_options.SetInterOpNumThreads(2);
    session_options.SetIntraOpNumThreads(2);

    std::cout << "[INFO] OrtSessionOptions Append CUDAExecutionProvider" << std::endl;
    OrtCUDAProviderOptions cuda_options{};
    auto model_dir = fs::path(model).parent_path();
    auto engine_dir = model_dir / "trt_engines";
    fs::create_directory(engine_dir);

    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&tensorrt_options));
                
    std::vector<const char*> option_keys = {
        "trt_dla_enable",
        "trt_dla_core",
        "trt_max_workspace_size",
        "trt_min_subgraph_size",
        "trt_fp16_enable",

        // below options are strongly recommended !
        "trt_engine_cache_enable",
        "trt_engine_cache_path",
        "trt_timing_cache_enable",
        "trt_timing_cache_path",
    };
    std::vector<const char*> option_values = {
        "1",
        "0",
        "2147483648",
        "3",
        "1",
        "1",
        engine_dir.c_str(), // can be same as the engine cache folder
        "1",
        engine_dir.c_str(), // can be same as the engine cache folder
     };

    Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(tensorrt_options,
                                                        option_keys.data(), option_values.data(), option_keys.size()));


    // this implicitly sets "has_user_compute_stream"
    Ort::ThrowOnError(api.UpdateTensorRTProviderOptionsWithValue(tensorrt_options, "user_compute_stream", stream.cudaPtr()));

    /// below code can be used to print all options

    cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
    cuda_options.gpu_mem_limit = 0;
    cuda_options.arena_extend_strategy = 1;     
    cuda_options.do_copy_in_default_stream = 1; 
    cuda_options.has_user_compute_stream = 1;
    cuda_options.user_compute_stream = stream.cudaPtr();
    cuda_options.default_memory_arena_cfg = nullptr;
    
    ///session_options.AppendExecutionProvider_TensorRT_V2(*tensorrt_options);
    session_options.AppendExecutionProvider_CUDA(cuda_options);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    auto model_path = model;
    // auto embedded_engine = fs::path(model_path).replace_filename(
    //     fs::path(model_path).stem().concat("_embedded.onnx")); 
    // if (fs::exists(embedded_engine)) {
    //     model_path = embedded_engine;
    //     std::cout << "Loading embedded model " << model_path << std::endl;
    // }
    Session = std::make_unique<Ort::Session>(env, model_path.c_str(), session_options);

    // Initial Extractor
    size_t numInputNodes = Session->GetInputCount();
    InputNodeNames.reserve(numInputNodes);
    for (size_t i = 0; i < numInputNodes; i++)
    {
        InputNodeNames.emplace_back(strdup(Session->GetInputNameAllocated(i, allocator).get()));
        InputNodeShapes_.emplace_back(Session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
    }

    int srcInputTensorSize = InputNodeShapes_[0][0] * InputNodeShapes_[0][1] * InputNodeShapes_[0][2] * InputNodeShapes_[0][3];
    //std::cout << "[INFO] Input size" << srcInputTensorSize << std::endl;

    size_t numOutputNodes = Session->GetOutputCount();
    OutputNodeNames.reserve(numOutputNodes);
    for (size_t i = 0; i < numOutputNodes; i++)
    {
        OutputNodeNames.emplace_back(strdup(Session->GetOutputNameAllocated(i, allocator).get()));
        OutputNodeShapes_.emplace_back(Session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape());
    }

    gpu_allocator = Ort::Allocator(*Session.get(), pinned);
    binding = Ort::IoBinding(*Session.get());
    std::cout << "[INFO] ONNXRuntime environment created successfully." << std::endl;


    output.create(OutputNodeShapes_[0][0], OutputNodeShapes_[0][1], CV_32F);
    floatMat = cv::cuda::createContinuous(COS_RESIZE, CV_32FC3);

    binding.BindInput("image",
        Ort::Value::CreateTensor<float>(
            memory_info_cuda, (float *) floatMat.cudaPtr(), 3 * COS_RESIZE.area() * sizeof(float),
            InputNodeShapes_[0].data(), InputNodeShapes_[0].size()));
    binding.BindOutput("embedding", 
    Ort::Value::CreateTensor<float>(
            memory_info_cuda, (float *) output.createGpuMatHeader().cudaPtr(), (size_t) output.size().area() * sizeof(float),
            OutputNodeShapes_[0].data(), OutputNodeShapes_[0].size()));
}

GeoNetOnnxRunner::~GeoNetOnnxRunner() {

}


void GeoNetOnnxRunner::compute_embedding(const cv::Mat& img, std::vector<float>& out) {
    const int cropSize = MIN(img.cols, img.rows);
    const int offsetW = (img.cols - cropSize) / 2;
    const int offsetH = (img.rows - cropSize) / 2;
    const cv::Rect centerCrop(offsetW, offsetH, cropSize, cropSize);
    img(centerCrop).copyTo(input);

    // convert RGB to grey-scale image in [0,1]
    if(input.channels() > 1) {
        cv::cuda::cvtColor(input, cvtColorMat, cv::COLOR_BGR2RGB, 0, stream);
    } else {
        cv::cuda::cvtColor(input, cvtColorMat, cv::COLOR_GRAY2RGB, 0, stream);
    }

    cv::cuda::resize(cvtColorMat, resizeMat, COS_RESIZE, 0, 0, cv::INTER_LINEAR, stream);
    resizeMat.convertTo(floatMat, CV_32FC3, 1.0 / 255.0, 0.0, stream);

    try {
        binding.SynchronizeInputs();
        Session->Run(Ort::RunOptions{nullptr}, binding);
        binding.SynchronizeOutputs();
        out.clear();
        output.createMatHeader().copyTo(out);
    } catch (const std::exception &ex)
    {
        std::cerr << "[ERROR] Global descriptor inference failed : " << ex.what();
    }
}
    