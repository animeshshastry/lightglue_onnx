#pragma once

#include <memory>
#include <cuda_runtime.h>
#include <string>
#include <iostream>
#include <condition_variable>
#include <functional>
#include <future>

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <NvInferRuntime.h>
#include <opencv2/opencv.hpp>

using namespace cv::cuda;
using namespace nvinfer1;

namespace cuda {

#define checkErrors(ans) \
    { cudaAssert((ans), __FILE__, __LINE__); }

#define throwOnError(ans) { cuda::cudaAssert((ans), __FILE__, __LINE__, false); }

inline void cudaAssert(cudaError_t code, const char* file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "gpuError: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
        else throw std::runtime_error(cudaGetErrorString(code));
    }
}

template <class T>
T* cuMalloc(size_t size) {
    T* ptr;
    checkErrors(cudaMalloc((void**)&ptr, size));
    return ptr;
}

template <class T>
T* cuMallocManaged(size_t size) {
    T* ptr;
    checkErrors(cudaMallocManaged(&ptr, size));
    return ptr;
}

template <class T>
T* cuMallocHost(size_t size) {
    T* ptr;
    checkErrors(cudaMallocHost(&ptr, size));
    return ptr;
}

template <class T, bool host = false>
struct cuDeleter {
    void operator()(T* ptr) { checkErrors(host? cudaFreeHost(ptr) : cudaFree(ptr)); }
};

template <class T, bool host = false>
using unique_ptr = std::unique_ptr<T, cuDeleter<T, host>>;

template <class T>
using shared_ptr = std::shared_ptr<T>;

template <class T, bool host = false>
shared_ptr<T> make_shared(long long int numElements) {
    return std::shared_ptr<T>(host? cuMallocHost<T>(sizeof(T) * numElements): cuMalloc<T>(sizeof(T) * numElements), cuDeleter<T, host>());
}

template <class T, bool host = false>
unique_ptr<T, host> make_unique(long long int numElements) {
    return std::unique_ptr<T, cuDeleter<T, host>>(host? cuMallocHost<T>(sizeof(T) * numElements): cuMalloc<T>(sizeof(T) * numElements), cuDeleter<T, host>());
}

template <class T>
shared_ptr<T> unified_shared(long long int numElements) {
    return std::shared_ptr<T>(cuMallocManaged<T>(sizeof(T) * numElements), cuDeleter<T>());
}

template <class T>
unique_ptr<T> unified_unique(long long int numElements) {
    return std::unique_ptr<T, cuDeleter<T>>(cuMallocManaged<T>(sizeof(T) * numElements),
                                            cuDeleter<T>());
}

}  // namespace cuda

#define __FILENAME__ (strrchr(__FILE__, '/') ? strrchr(__FILE__, '/') + 1 : __FILE__)

namespace cslam_trt {

    class TRTLogger : public nvinfer1::ILogger {
    private:
        TRTLogger() {}
        TRTLogger(const TRTLogger&) = delete;
        TRTLogger& operator=(const TRTLogger&) = delete;
    public:
        static TRTLogger& getInstance() {
            static TRTLogger instance;
            return instance;
        }
        int level = 2;
        void log(Severity severity, const char* msg) noexcept {
            if((int) severity > level)
                return;

            using namespace std;
            string s;
            switch (severity) {
                case Severity::kINTERNAL_ERROR:
                    s = "INTERNAL_ERROR";
                    break;
                case Severity::kERROR:
                    s = "ERROR";
                    break;
                case Severity::kWARNING:
                    s = "WARNING";
                    break;
                case Severity::kINFO:
                    s = "INFO";
                    break;
                case Severity::kVERBOSE:
                    s = "VERBOSE";
                    break;
            }
            cout << __FILENAME__ << " " << s << ": " << msg << endl;
        }
    };

    template<typename T>
    struct Destroy {
        void operator()(T *t) const {
           delete t;
        }
    };

    class OutputAllocator : public nvinfer1::IOutputAllocator {
    public:
        OutputAllocator(uint64_t existingSize, void * ptr) {
            allocated_size = existingSize;
            outputPtr = ptr;
        }
        void* reallocateOutputAsync(char const* tensorName, void* currentMemory, uint64_t size, uint64_t alignment, cudaStream_t stream) noexcept override;
        void notifyShape(char const* tensorName, nvinfer1::Dims const& dims) noexcept override;

        void* getBuffer() {
            return outputPtr;
        }

        std::vector<int64_t>& getOutputShape() {
            return output_shapes;
        }

        uint64_t getSize() {
            return allocated_size;
        }

        ~OutputAllocator() override {
            cudaFree(outputPtr);
        }

    private:
        void* outputPtr{nullptr};
        uint64_t allocated_size = 0;
        std::vector<int64_t> output_shapes;
    };

    #define LOG_DEBUG(msg) {std::ostringstream _s; _s << msg; TRTLogger::getInstance().log(ILogger::Severity::kVERBOSE, _s.str().c_str());}
    #define LOG_INFO(msg) {std::ostringstream _s; _s << msg; TRTLogger::getInstance().log(ILogger::Severity::kINFO, _s.str().c_str());}
    #define LOG_WARN(msg) {std::ostringstream _s; _s << msg; TRTLogger::getInstance().log(ILogger::Severity::kWARNING, _s.str().c_str());}
    #define LOG_ERROR(msg) {std::ostringstream _s; _s << msg; TRTLogger::getInstance().log(ILogger::Severity::kERROR, _s.str().c_str());}

    class TRTRunner
    {
    protected:
        TRTLogger& logger = TRTLogger::getInstance();
        std::unique_ptr<IRuntime, Destroy<IRuntime>> runtime;
        std::unique_ptr<ICudaEngine, Destroy<ICudaEngine>> engine;
        std::unique_ptr<IExecutionContext, Destroy<IExecutionContext>> context;
        std::string name;
        std::mutex inferenceLock;

		cudaStream_t cuStream;
        Stream stream;
        int dlaCore;

    public:
        explicit TRTRunner(const std::string name, const std::string model, int logLevel = 2, int dlaCore = -1);
        ~TRTRunner()  {
            cudaStreamDestroy(cuStream);
        }
    };
}
