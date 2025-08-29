/**
 * @file main.cpp
 * @author letterso
 * @brief modified form OroChippw/LightGlue-OnnxRunner
 * @version 0.5
 * @date 2023-11-20
 *
 * @copyright Copyright (c) 2023
 *
 */

#include <iostream>
#include <fstream>
#include <thread>
#include <vector>
#include <chrono>
#include <algorithm>
#include <opencv2/opencv.hpp>
#include <filesystem>

#include "Configuration.hpp"
#include "BaseOnnxRunner.hpp"
#include "LightGlueOnnxRunner.hpp"
#include "SuperpointTRT.hpp"
#include "ament_index_cpp/get_package_share_directory.hpp"

namespace fs = std::filesystem;
using namespace lightglue;

inline bool fileExists(const std::string &filename)
{
    std::ifstream file(filename.c_str());
    return file.good();
}

std::vector<cv::Mat> ReadImage(std::vector<cv::String> image_filelist, bool grayscale = false)
{
    /*
    Func:
        Read an image from path as RGB or grayscale

    */
    int mode = cv::IMREAD_COLOR;
    if (grayscale)
    {
        mode = grayscale ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR;
    }

    std::vector<cv::Mat> image_matlist;
    for (const auto &file : image_filelist)
    {
        std::cout << "[FILE INFO] : " << file << std::endl;
        cv::Mat image = cv::imread(file, mode);
        if (image.empty())
        {
            throw std::runtime_error("[ERROR] Could not read image at " + file);
        }
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        image_matlist.emplace_back(gray);
    }

    return image_matlist;
}

int main(int argc, char *argv[])
{
    /* ****** CONFIG START ****** */
    bool end2end = false;

    // bool end2end = true;
    // std::string lightglue_path = THIS_COM + std::string("/weights/superpoint_lightglue_end2end_512.onnx");

    // Type of feature extractor. Supported extractors are 'superpoint' and 'disk'.
    std::string extractor_type = "superpoint";
    // Sample image size for ONNX tracing , resize the longer side of the images to this value. Supported image size {512 , 1024 , 2048}
    unsigned int image_size = 512;
    bool grayscale = false;
    std::string device = "cuda"; // Now support "cpu" / "cuda"
    bool viz = true;
    float matchThresh = 0.1f;
    auto containerDir = fs::path(ament_index_cpp::get_package_share_directory("lightglue_onnx"));
    fs::path image_path1 = containerDir / "assets/DSC_0410.JPG";
    fs::path image_path2 = containerDir  / "assets/DSC_0411.JPG";
    fs::path image_path3 = containerDir  / "assets/DSC_0410.JPG";
    fs::path image_path4 = containerDir  / "assets/DSC_0411.JPG";

    fs::path save_path = fs::current_path() / "matcher_output";
    fs::create_directories(save_path);
    /* ****** CONFIG END ****** */

    /* ****** Load Cfg , Mode And Image Start****** */
    Configuration cfg;
    cfg.extractorUseTrt = true;
    cfg.matcherUseTrt = true;
    cfg.buildWithDLA = false;

    cfg.isEndtoEnd = end2end;
    cfg.grayScale = grayscale;
    cfg.image_size = image_size;
    cfg.threshold = matchThresh;
    cfg.device = device;
    cfg.viz = viz;
    cfg.verboseTrTLog = false;
    cfg.extractorImageDims.height = 680;
    cfg.extractorImageDims.width = 1024;
    std::transform(cfg.extractorType.begin(), cfg.extractorType.end(),
                   cfg.extractorType.begin(), ::tolower);

    std::vector<cv::String> image_filelist1 {image_path1.string(), image_path2.string(), image_path3.string(), image_path4.string()};
    std::vector<cv::String> image_filelist2 { image_path2.string(), image_path1.string(), image_path4.string(), image_path3.string()};

    std::cout << "[INFO] => Building Image Matlist1" << std::endl;
    std::vector<cv::Mat> image_matlist1 = ReadImage(image_filelist1, cfg.grayScale);
    std::cout << "[INFO] => Building Image Matlist2" << std::endl;
    std::vector<cv::Mat> image_matlist2 = ReadImage(image_filelist2, cfg.grayScale);
    /* ****** Load Cfg , Mode And Image End****** */
    std::string extractor_path = std::string();
    std::string lightglue_path = std::string();

    std::vector<std::tuple<std::string, std::string, std::string>> pipelines {
        //std::make_tuple<std::string, std::string, std::string>("superpoint", "/models/superpoint_1536.onnx", "/models/superpoint_lightglue_1536.onnx"),
        std::make_tuple<std::string, std::string, std::string>("superpoint", "/models/superpoint_1024.onnx", "/models/superpoint_lightglue_1024.onnx"),
        std::make_tuple<std::string, std::string, std::string>("sift", "", "/models/sift_lightglue_1024.onnx"),
        std::make_tuple<std::string, std::string, std::string>("xfeat", "/models/xfeat_1024.onnx", "/models/xfeat_lightglue_1024.onnx"),
        std::make_tuple<std::string, std::string, std::string>("xfeat_2048", "/models/xfeat_2048.onnx", "/models/xfeat_lightglue_2048.onnx"),
        // std::make_tuple<std::string, std::string, std::string>("disk", "/models/disk_1024.onnx", "/models/disk_lightglue_fused_fp16.onnx"),
    };
    /* ****** ONNX Infer Start****** */
    int i = 0;
    for (auto pipeline = pipelines.begin(); pipeline != pipelines.end(); ++pipeline) {

        std::shared_ptr<LightGlueOnnxRunner> FeatureMatcher = std::make_shared<LightGlueOnnxRunner>();
        cfg.extractorType = std::get<0>(*pipeline);
        cfg.extractorPath = std::get<1>(*pipeline);
        cfg.lightgluePath = std::get<2>(*pipeline);
        FeatureMatcher->InitOrtEnv(cfg);
        FeatureMatcher->SetMatchThresh(cfg.threshold);
        

        auto iter1 = image_matlist1.begin();
        auto iter2 = image_matlist2.begin();
        std::string mode = "LightGlueDecoupleOnnxRunner";

        for (; iter1 != image_matlist1.end() && iter2 != image_matlist2.end();
            ++iter1, ++iter2)
        {
            auto startTime = std::chrono::steady_clock::now();
            auto out = FeatureMatcher->InferenceImage(cfg, *iter1, *iter2);
            auto matched = FeatureMatcher->Matcher_MatchesToKeypoints(std::get<0>(out), std::get<1>(out), std::get<2>(out));
            auto endTime = std::chrono::steady_clock::now();

            auto elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
            std::cout << "[INFO] " << mode << " single picture whole process takes time : "
                    << elapsedTime << " ms" << std::endl;
            std::cout << "[INFO] " << "Matches (" << matched.first[0].pt.x << "," << matched.first[0].pt.y << ") ("
            << matched.second[0].pt.x << "," << matched.second[0].pt.y << ")" << std::endl;
            // std::cout << "[INFO] " << "TRT: (" << kpts_a.first[0].pt.x << "," << kpts_a.first[0].pt.y << ") ("
            // << kpts_b.first[0].pt.x << "," << kpts_b.first[0].pt.y << ")" << std::endl;
            cv::Mat outImg;
            cv::drawMatches(*iter1, std::get<0>(out), *iter2, std::get<1>(out), std::get<2>(out), outImg);
            std::stringstream filename;
            filename << "matched_" << cfg.extractorType << "_" << i << ".png";
            auto saveFilePath = save_path / filename.str();
            cv::imwrite(saveFilePath, outImg);
            i++;
        }
        /* ****** ONNX Infer End****** */


        printf("[INFO] Decouple model extractor inference %zu images mean cost %.2f ms , matcher mean cost %.2f", image_filelist1.size(),
                (FeatureMatcher->GetTimer("extractor") / image_filelist1.size()), (FeatureMatcher->GetTimer("matcher") / image_filelist1.size()));
    }

    return EXIT_SUCCESS;
}
