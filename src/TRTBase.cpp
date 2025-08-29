#include "TRTBase.hpp"
#include <fstream>
#include <sstream>
#include <opencv2/cudaarithm.hpp>
#include <thread>
#include <filesystem>
#include <opencv2/core/cuda_stream_accessor.hpp>

using namespace cslam_trt;
namespace fs = std::filesystem;
using namespace std;

void* OutputAllocator::reallocateOutputAsync(char const* /*tensorName*/, void* /*currentMemory*/, uint64_t size,
                                             uint64_t /*alignment*/, cudaStream_t /*stream*/) noexcept {
  // Some memory allocators return nullptr when allocating zero bytes, but TensorRT requires a non-null ptr
  // even for empty tensors, so allocate a dummy byte.
  size = std::max(size, static_cast<uint64_t>(1));
  if (size > allocated_size) {
    cudaFree(outputPtr);
    outputPtr = nullptr;
    allocated_size = 0;
    if (cudaMalloc(&outputPtr, size) == cudaSuccess) {
      allocated_size = size;
    }
  }
  // if cudaMalloc fails, returns nullptr.
  return outputPtr;
}

void OutputAllocator::notifyShape(char const* /*tensorName*/, nvinfer1::Dims const& dims) noexcept {
  output_shapes.clear();
  output_shapes.reserve(dims.nbDims);
  for (int i = 0; i < dims.nbDims; i++) {
    output_shapes.push_back(dims.d[i]);
  }
}

TRTRunner::TRTRunner(const std::string name, const std::string model, int logLevel, int dla) : name(name), dlaCore(dla) {
    // Load file, create engine
    cudaStreamCreate(&cuStream);
    stream = StreamAccessor::wrapStream(cuStream);
    logger.level = logLevel;
    LOG_INFO("Loading " << name << " engine");

    auto trt_engine = fs::path(model).replace_extension("engine");
    if (fs::is_symlink(trt_engine)) {
        trt_engine =  fs::path(model).parent_path() / fs::read_symlink(trt_engine);
    }
    ifstream in(trt_engine, ios::binary | ios::ate);
    if (!in)
        throw runtime_error(std::string("Cannot open engine: ").append(trt_engine));
    const int ss = in.tellg();
    in.seekg(0, ios::beg);
    // cout << "Input file size = " << ss << endl;
    void* modelMem = malloc(ss);
    in.seekg(0, std::ios::beg);
    if (0 == ss || !in.read((char *) modelMem, ss))
        throw runtime_error("Cannot read engine");
    
    runtime = unique_ptr<IRuntime, Destroy<IRuntime>>(createInferRuntime(logger));
    runtime->setMaxThreads(2);
    if(dlaCore < runtime->getNbDLACores() && dlaCore >= 0) {
        runtime->setDLACore(dlaCore);
    }
    engine = unique_ptr<ICudaEngine, Destroy<ICudaEngine>>(runtime->deserializeCudaEngine(modelMem, ss));
    free(modelMem);
    if (!engine)
        throw runtime_error("Deserialize error !");
    context = unique_ptr<IExecutionContext, Destroy<IExecutionContext>> (engine->createExecutionContext());

    // Very important, you must set batch size here, otherwise you get zero output !
}