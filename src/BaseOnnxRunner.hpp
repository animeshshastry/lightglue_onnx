#pragma once

#include <iostream>
#include <algorithm>
#include <chrono>
#include <string.h>
#include <stdlib.h>
#include <thread>
#include <memory>
#include "Configuration.hpp"
#include <opencv2/core.hpp>

namespace lightglue {
    class BaseFeatureMatchOnnxRunner
    {
    public:
        virtual int InitOrtEnv(Configuration cfg)
        {
            return EXIT_SUCCESS;
        }

        virtual float GetMatchThresh()
        {
            return 0.0f;
        }

        virtual void SetMatchThresh(float thresh) {}

        virtual double GetTimer(std::string name = "matcher")
        {
            return 0.0f;
        }

        virtual std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> InferenceImage(Configuration& cfg,
                                                                                            const cv::Mat &srcImage, const cv::Mat &destImage)
        {
            return std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>>();
        };

        virtual std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> GetKeypointsResult()
        {
            return std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>>();
        };
    };
}

