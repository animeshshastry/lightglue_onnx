#pragma once

#include <iostream>
#include <functional>
#include <opencv2/core.hpp>

namespace lightglue {
    cv::Mat NormalizeImage(cv::Mat &Image);

    std::vector<cv::Point2f> NormalizeKeypoints(std::vector<cv::Point2f> kpts, int h, int w);

    cv::Mat ResizeImage(const cv::Mat &Image, int size, float &scale, const std::string &fn = "max",
                        const std::string &interp = "area");

    cv::Mat RGB2Grayscale(cv::Mat &Image);
}

