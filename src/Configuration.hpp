#pragma once
#include <iostream>
#include <chrono>

struct ImgDims {
    int width = 0;
    int height = 0;
};
namespace lightglue {
    struct Configuration
    {
        std::string extractorPath;
        std::string lightgluePath;

        std::string extractorType = "superpoint";

        ImgDims extractorImageDims;
        bool isEndtoEnd = false;
        bool grayScale = false;
        bool matcherUseTrt = false;
        bool extractorUseTrt = false;
        bool buildWithDLA = false;
        std::string dlaCore = "0";
        bool verboseTrTLog = false;
        float extractorThreshold = 0.001f;
        unsigned int image_size = 512;
        float threshold = 0.0f;

        std::string device = "cuda";
        bool viz = false;
    };
}
