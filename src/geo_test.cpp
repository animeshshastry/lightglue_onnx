

#include "GeoNetTRT.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
#include "ament_index_cpp/get_package_share_directory.hpp"

namespace fs = std::filesystem;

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
    int i = 0;
    for (const auto &file : image_filelist)
    {
        std::cout << "[FILE INFO] : " << file << std::endl;
        cv::Mat image = cv::imread(file, mode);
        if (image.empty())
        {
            throw std::runtime_error("[ERROR] Could not read image at " + file);
        }
        
        cv::Mat colorcvt;
        cv::cvtColor(image, colorcvt, cv::COLOR_BGR2GRAY);
        if (i < 4) {
            image_matlist.emplace_back(colorcvt);
        } else {
            image_matlist.emplace_back(image);
        }
        i++;
    }

    return image_matlist;
}

float cosine_similarity(float *A, float *B, unsigned int len) {
    float dot = 0.0, denom_a = 0.0, denom_b = 0.0;
    for(unsigned int i = 0u; i < len; i++) {
        dot += A[i] * B[i];
        denom_a += A[i] * A[i];
        denom_b += B[i] * B[i];
    }
    return dot / (sqrt(denom_a) * sqrt(denom_b));
}

int main(int argc, char *argv[])
{
    /* ****** CONFIG START ****** */

	auto containerDir = fs::path(ament_index_cpp::get_package_share_directory("lightglue_onnx"));
    fs::path image_path1 = containerDir / "assets/DSC_0410.JPG";
    fs::path image_path2 = containerDir / "assets/DSC_0411.JPG";
    fs::path image_path3 = containerDir / "assets/sacre_coeur1.jpg";
    fs::path image_path4 = containerDir / "assets/sacre_coeur2.jpg";
    fs::path save_path = containerDir / "assets/";
//  image_path3.string(), image_path4.string(),
    std::vector<cv::String> image_filelist1 {image_path1.string(), image_path2.string(),image_path3.string(), image_path4.string(),
                                            image_path1.string(), image_path2.string(),image_path3.string(), image_path4.string(),};

    std::cout << "[INFO] => Building Image Matlist1" << std::endl;
    std::vector<cv::Mat> image_matlist1 = ReadImage(image_filelist1, false);
    /* ****** Load Cfg , Mode And Image End****** */

    /* ****** ONNX Infer Start****** */
    std::shared_ptr<cslam_trt::GlobalDescriptorRunner> GlobalMatcher = std::make_shared<cslam_trt::GeoNetOnnxRunner>("/models/CosplaceResNet50_128.onnx");

    auto iter1 = image_matlist1.begin();
    std::string mode = "COSPLACE";
    std::vector<std::vector<float>> embeddings;

    for (; iter1 != image_matlist1.end();
         ++iter1)
    {
        auto startTime = std::chrono::steady_clock::now();
        std::vector<float> embedding{};
        GlobalMatcher->compute_embedding(*iter1, embedding);
        auto endTime = std::chrono::steady_clock::now();
        std::cout << embedding.size() << " Embedding cosine similarities : ";
        embeddings.insert(embeddings.cbegin(), embedding);
        for(int i = 0; i < embeddings.size(); i++) {
            std::cout << cosine_similarity(embeddings[i].data(), embedding.data(), embedding.size()) << " ";
        }
        std::cout << std::endl;

        auto elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
        std::cout << "[INFO] " << mode << " single picture whole process takes time : "
                  << elapsedTime << " ms" <<  "  embedding" << embedding[0] << " " << embedding[1] << " " << embedding[2] << " " << embedding[3] << std::endl;
    }

    GlobalMatcher = std::make_shared<cslam_trt::GeoNetTRT>("/models/trt_engines/EigenplacesResNet50_128.engine");

    iter1 = image_matlist1.begin();
    embeddings.clear();
    for (; iter1 != image_matlist1.end();
        ++iter1)
    {
        auto startTime = std::chrono::steady_clock::now();
        std::vector<float> embedding{};
        GlobalMatcher->compute_embedding(*iter1, embedding);
        auto endTime = std::chrono::steady_clock::now();
        std::cout << embedding.size() << " Embedding cosine similarities : ";
        embeddings.insert(embeddings.cbegin(), embedding);
        for(int i = 0; i < embeddings.size(); i++) {
            std::cout << cosine_similarity(embeddings[i].data(), embedding.data(), embedding.size()) << " ";
        }
        std::cout << std::endl;

        auto elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
        std::cout << "[INFO] " << mode << " single picture whole process takes time : "
                  << elapsedTime << " ms" <<  "  embedding" << embedding[0] << " " << embedding[1] << " " << embedding[2] << " " << embedding[3] << std::endl;
    }
    /* ****** ONNX Infer End****** */


    // printf("[INFO] Decouple model extractor inference %zu images mean cost %.2f ms , matcher mean cost %.2f", image_filelist1.size(),
    //         (FeatureMatcher->GetTimer("extractor") / image_filelist1.size()), (FeatureMatcher->GetTimer("matcher") / image_filelist1.size()));
    

    return EXIT_SUCCESS;
}