#ifndef AI_DECISION_VISION_PROCESSOR_HPP
#define AI_DECISION_VISION_PROCESSOR_HPP

#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <ctime>
#include <cmath>
#include <opencv2/opencv.hpp>
#include <ai_decision/types.hpp>
#include <nlohmann/json.hpp>
#include <curl/curl.h>

namespace ai_decision {

class VisionProcessor {
public:
    VisionProcessor() : grounding_sam_url_("http://localhost:8001") {}
    
    void set_grounding_sam_url(const std::string& url) {
        grounding_sam_url_ = url;
    }
    
    static std::string encode_image_base64(const cv::Mat& image) {
        std::vector<uchar> buffer;
        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 85};
        cv::imencode(".jpg", image, buffer, params);
        
        static const char* base64_chars = 
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        
        std::string result;
        result.reserve(((buffer.size() + 2) / 3) * 4);
        
        for (size_t i = 0; i < buffer.size(); i += 3) {
            uint32_t octet_a = i < buffer.size() ? buffer[i] : 0;
            uint32_t octet_b = i + 1 < buffer.size() ? buffer[i + 1] : 0;
            uint32_t octet_c = i + 2 < buffer.size() ? buffer[i + 2] : 0;
            
            uint32_t triple = (octet_a << 16) | (octet_b << 8) | octet_c;
            
            result += base64_chars[(triple >> 18) & 0x3F];
            result += base64_chars[(triple >> 12) & 0x3F];
            result += (i + 1 < buffer.size()) ? base64_chars[(triple >> 6) & 0x3F] : '=';
            result += (i + 2 < buffer.size()) ? base64_chars[triple & 0x3F] : '=';
        }
        
        return result;
    }
    
    // 使用深度图像获取物体中心距离
    static float get_depth_at_center(const cv::Mat& depth_image, int center_x, int center_y, int box_width, int box_height) {
        if (depth_image.empty()) {
            return -1.0f;
        }
        
        // 采样边界框中心区域的深度值
        int x1 = std::max(0, center_x - box_width / 4);
        int x2 = std::min(depth_image.cols - 1, center_x + box_width / 4);
        int y1 = std::max(0, center_y - box_height / 4);
        int y2 = std::min(depth_image.rows - 1, center_y + box_height / 4);
        
        std::vector<float> depths;
        
        // 支持 32FC1 (float, 米) 和 16UC1 (uint16_t, 毫米) 两种格式
        if (depth_image.type() == CV_32F) {
            // 32FC1 格式，单位是米
            for (int y = y1; y <= y2; y += 2) {
                for (int x = x1; x <= x2; x += 2) {
                    float depth_m = depth_image.at<float>(y, x);
                    if (std::isfinite(depth_m) && depth_m > 0.1f && depth_m < 20.0f) {
                        depths.push_back(depth_m);
                    }
                }
            }
        } else if (depth_image.type() == CV_16U) {
            // 16UC1 格式，单位是毫米
            for (int y = y1; y <= y2; y += 2) {
                for (int x = x1; x <= x2; x += 2) {
                    uint16_t depth_mm = depth_image.at<uint16_t>(y, x);
                    if (depth_mm > 100 && depth_mm < 20000) {
                        depths.push_back(depth_mm / 1000.0f);
                    }
                }
            }
        }
        
        if (depths.empty()) {
            return -1.0f;
        }
        
        // 使用中值滤波去除噪声
        std::sort(depths.begin(), depths.end());
        return depths[depths.size() / 2];
    }
    
    // 编码深度图像为原始字节（base64）
    static std::string encode_depth_raw_base64(const cv::Mat& depth_image) {
        std::string result;
        
        if (depth_image.type() == CV_32F) {
            // 32FC1: 直接编码原始浮点数据
            const char* data = reinterpret_cast<const char*>(depth_image.data);
            size_t data_size = depth_image.total() * depth_image.elemSize();
            result = base64_encode(data, data_size);
        } else if (depth_image.type() == CV_16U) {
            // 16UC1: 直接编码原始数据
            const char* data = reinterpret_cast<const char*>(depth_image.data);
            size_t data_size = depth_image.total() * depth_image.elemSize();
            result = base64_encode(data, data_size);
        } else {
            // 其他格式：尝试转换为 16UC1
            cv::Mat converted;
            depth_image.convertTo(converted, CV_16U);
            const char* data = reinterpret_cast<const char*>(converted.data);
            size_t data_size = converted.total() * converted.elemSize();
            result = base64_encode(data, data_size);
        }
        
        return result;
    }
    
    static std::string base64_encode(const char* data, size_t size) {
        static const char* base64_chars = 
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        
        std::string result;
        result.reserve(((size + 2) / 3) * 4);
        
        for (size_t i = 0; i < size; i += 3) {
            uint32_t octet_a = i < size ? static_cast<uint8_t>(data[i]) : 0;
            uint32_t octet_b = i + 1 < size ? static_cast<uint8_t>(data[i + 1]) : 0;
            uint32_t octet_c = i + 2 < size ? static_cast<uint8_t>(data[i + 2]) : 0;
            
            uint32_t triple = (octet_a << 16) | (octet_b << 8) | octet_c;
            
            result += base64_chars[(triple >> 18) & 0x3F];
            result += base64_chars[(triple >> 12) & 0x3F];
            result += (i + 1 < size) ? base64_chars[(triple >> 6) & 0x3F] : '=';
            result += (i + 2 < size) ? base64_chars[triple & 0x3F] : '=';
        }
        
        return result;
    }
    
    ScanResult scan(const cv::Mat& image, const std::string& text_prompt = "table . chair . door . desk",
                    const cv::Mat& depth_image = cv::Mat()) {
        std::cout << "[DEBUG] VisionProcessor::scan() calling GroundingSAM" << std::endl;
        
        ScanResult result;
        result.scan_id = "scan_" + std::to_string(std::time(nullptr));
        
        std::string base64 = encode_image_base64(image);
        std::cout << "[DEBUG] Image encoded, base64 length: " << base64.length() << std::endl;
        
        bool has_depth = !depth_image.empty();
        std::string depth_base64;
        int depth_width = 0, depth_height = 0;
        if (has_depth) {
            // 使用原始字节编码深度图像，而不是 JPEG
            depth_base64 = encode_depth_raw_base64(depth_image);
            depth_width = depth_image.cols;
            depth_height = depth_image.rows;
            std::cout << "[DEBUG] Depth image encoded: " << depth_width << "x" << depth_height 
                      << ", type=" << depth_image.type() << ", base64 length: " << depth_base64.length() << std::endl;
        }
        
        try {
            nlohmann::json request_body;
            request_body["image"] = base64;
            request_body["text_prompt"] = text_prompt;
            request_body["box_threshold"] = 0.3;
            request_body["text_threshold"] = 0.25;
            request_body["estimate_3d"] = true;
            if (has_depth) {
                request_body["depth_image"] = depth_base64;
                request_body["depth_width"] = depth_width;
                request_body["depth_height"] = depth_height;
            }
            
            std::string url = grounding_sam_url_ + "/detect";
            std::cout << "[DEBUG] Calling GroundingSAM: " << url << std::endl;
            
            std::string response = http_post(url, request_body.dump(), "application/json");
            std::cout << "[DEBUG] GroundingSAM response length: " << response.length() << std::endl;
            
            nlohmann::json response_json = nlohmann::json::parse(response);
            
            if (response_json.value("success", false)) {
                if (response_json.contains("detections") && response_json["detections"].is_array()) {
                    for (const auto& det : response_json["detections"]) {
                        DetectedObject obj;
                        obj.id = det.value("label", "unknown") + "_" + std::to_string(result.objects.size());
                        obj.type = det.value("label", "");
                        obj.confidence = det.value("confidence", 0.0f);
                        
                        // 优先使用深度图像获取的距离
                        float depth_distance = -1.0f;
                        if (det.contains("depth_distance_m")) {
                            depth_distance = det["depth_distance_m"].get<float>();
                        }
                        
                        if (det.contains("distance_m")) {
                            obj.distance = det["distance_m"].get<float>();
                        }
                        if (det.contains("angle_deg")) {
                            obj.angle = det["angle_deg"].get<float>();
                        }
                        
                        // 如果有深度距离，使用深度距离（更准确）
                        if (depth_distance > 0) {
                            std::cout << "[DEBUG] Using depth distance: " << depth_distance 
                                      << "m (estimated: " << obj.distance << "m)" << std::endl;
                            obj.distance = depth_distance;
                        }
                        
                        if (det.contains("robot_frame")) {
                            auto& rf = det["robot_frame"];
                            if (depth_distance < 0) {
                                obj.distance = rf.value("x", 0.0f);
                            }
                            float y = rf.value("y", 0.0f);
                            obj.angle = std::atan2(y, obj.distance) * 180.0f / 3.14159f;
                        }
                        
                        result.objects.push_back(obj);
                        std::cout << "[DEBUG] Detected: " << obj.type << " at " << obj.distance 
                                  << "m, " << obj.angle << "deg (conf: " << obj.confidence << ")" << std::endl;
                    }
                }
            } else {
                std::cout << "[WARN] GroundingSAM returned success=false" << std::endl;
            }
            
        } catch (const std::exception& e) {
            std::cerr << "[ERROR] GroundingSAM call failed: " << e.what() << std::endl;
        }
        
        std::cout << "[DEBUG] Scan result: " << result.objects.size() << " objects" << std::endl;
        return result;
    }
    
    ScanResult detect_object(const cv::Mat& image, const std::string& target, 
                             const cv::Mat& depth_image = cv::Mat()) {
        std::string prompt = target + " . " + target + " . " + target;
        return scan(image, prompt, depth_image);
    }

private:
    std::string grounding_sam_url_;
    
    std::string http_post(const std::string& url, const std::string& body, const std::string& content_type) {
        CURL* curl = curl_easy_init();
        if (!curl) {
            throw std::runtime_error("Failed to initialize CURL");
        }
        
        std::string response_string;
        struct curl_slist* headers = nullptr;
        
        // CRITICAL FIX: Create persistent string before passing to curl_slist_append
        std::string content_type_header = "Content-Type: " + content_type;
        headers = curl_slist_append(headers, content_type_header.c_str());
        
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, +[](void* contents, size_t size, size_t nmemb, std::string* s) -> size_t {
            size_t newLength = size * nmemb;
            s->append((char*)contents, newLength);
            return newLength;
        });
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_string);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);
        
        CURLcode res = curl_easy_perform(curl);
        curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
        
        if (res != CURLE_OK) {
            throw std::runtime_error("HTTP POST failed: " + std::string(curl_easy_strerror(res)));
        }
        
        return response_string;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_VISION_PROCESSOR_HPP
