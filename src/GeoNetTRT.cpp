#include "GeoNetTRT.hpp"
#include <fstream>
#include <opencv2/cudaarithm.hpp>
#include <thread>
#include <filesystem>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudawarping.hpp>

using namespace std;
using namespace nvinfer1;
using namespace cslam_trt;
namespace fs = std::filesystem;
static const cv::Size COS_RESIZE {224, 224};
using namespace nvinfer1;


//======================================================================================================================

/// Using unique_ptr with Destroy is optional, but beats calling destroy() for everything
/// Borrowed from the NVidia tutorial, nice C++ skills !

GeoNetTRT::GeoNetTRT(const std::string model, int logLevel) {
    // Load file, create engine
    logger.level = logLevel;
    logger.log(ILogger::Severity::kINFO, "Loading GeoNet Engine");
    int batchSize = 2;

    auto trt_engine = fs::path(model).replace_extension("engine");
    if (fs::is_symlink(trt_engine)) {
        trt_engine =  fs::path(model).parent_path() / fs::read_symlink(trt_engine);
    }
    ifstream in(trt_engine, ios::binary | ios::ate);
    if (!in)
        throw runtime_error(std::string("Cannot open GeoNet Engine: ").append(trt_engine));
    const int ss = in.tellg();
    in.seekg(0, ios::beg);
    // cout << "Input file size = " << ss << endl;
    void* modelMem = malloc(ss);
    in.seekg(0, std::ios::beg);
    if (0 == ss || !in.read((char *) modelMem, ss))
        throw runtime_error("Cannot read GeoNet Engine");
    
    runtime = unique_ptr<IRuntime, Destroy<IRuntime>>(createInferRuntime(logger));
    if(runtime->getNbDLACores() > 0) {
        runtime->setDLACore(1);
    }
    engine = unique_ptr<ICudaEngine, Destroy<ICudaEngine>>(runtime->deserializeCudaEngine(modelMem, ss));
    free(modelMem);
    if (!engine)
        throw runtime_error("Deserialize error !");
    context = unique_ptr<IExecutionContext, Destroy<IExecutionContext>> (engine->createExecutionContext());
    
    //floatMat = cv::cuda::GpuMat(COS_RESIZE, CV_32FC1);
    //resizeMat = cv::cuda::GpuMat(COS_RESIZE, CV_8UC3);
    floatMat = cv::cuda::createContinuous(COS_RESIZE, CV_32FC3);
    int total_bindings = engine->getNbIOTensors();
    buffers = std::vector<void *>(total_bindings);
    std::string inTensor, outTensor;
    for (int i = 0, end = total_bindings; i < end; ++i) {
      auto const& name = engine->getIOTensorName(i);
      auto const& mode = engine->getTensorIOMode(name);
      auto dims = engine->getTensorShape(name);
      if (mode == nvinfer1::TensorIOMode::kINPUT) {
        inTensor = std::string(name);
        auto dims = engine->getTensorShape(name);
        context->setTensorAddress(name, floatMat.cudaPtr());
      } else {
        outTensor = std::string(name);
        auto dims = engine->getTensorShape(name);
        output.create(dims.d[0], dims.d[1], CV_32F);
        context->setTensorAddress(name, output.createGpuMatHeader().cudaPtr());
      }
    }

    // Very important, you must set batch size here, otherwise you get zero output !
}

void GeoNetTRT::compute_embedding(const cv::Mat& img, std::vector<float>& out) {
    const int cropSize = MIN(img.cols, img.rows);
    const int offsetW = (img.cols - cropSize) / 2;
    const int offsetH = (img.rows - cropSize) / 2;
    //std::cout << " crop" << offsetW << offsetH << cropSize << std::endl;
    const cv::Rect centerCrop(offsetW, offsetH, cropSize, cropSize);
    img(centerCrop).copyTo(input);

    if(input.channels() > 1) {
        cv::cuda::cvtColor(input, cvtColorMat, cv::COLOR_BGR2RGB, 0, stream);
    } else {
        cv::cuda::cvtColor(input, cvtColorMat, cv::COLOR_GRAY2RGB, 0, stream);
    }

    cv::cuda::resize(cvtColorMat, resizeMat, COS_RESIZE, 0, 0, cv::INTER_LINEAR, stream);
    resizeMat.convertTo(floatMat, CV_32FC3, 1.0 / 255.0, 0.0, stream);

    // std::cout << " submitting image " << floatMat.rows << " " << floatMat.cols << " expecting " 
    //     << InputNodeShapes_[0][1] << " " << InputNodeShapes_[0][2] << " " << InputNodeShapes_[0][3] <<" " << std::endl;

    try {
        cv::cuda::Event inferenceComplete;
        context->enqueueV3((CUstream_st *) stream.cudaPtr());
        inferenceComplete.record(stream);
        inferenceComplete.waitForCompletion();
        output.createMatHeader().copyTo(out);
    } catch (const std::exception &ex)
    {
        std::cerr << "[ERROR] Global descriptor inference failed : " << ex.what();
    }
}
