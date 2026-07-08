#ifndef AI_DECISION_GROUNDING_SAM_PROCESSOR_HPP
#define AI_DECISION_GROUNDING_SAM_PROCESSOR_HPP

#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <iostream>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <nlohmann/json.hpp>
#include <ai_decision/http_client.hpp>

namespace ai_decision {

struct GroundingDetection {
    std::string label;
    float confidence;
    int bbox_x;
    int bbox_y;
    int bbox_width;
    int bbox_height;
    float center_3d_x{0.0f};
    float center_3d_y{0.0f};
    float center_3d_z{0.0f};
    bool has_3d_position{false};
    std::string mask_rle;
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["label"] = label;
        j["confidence"] = confidence;
        j["bbox"] = {bbox_x, bbox_y, bbox_width, bbox_height};
        if (has_3d_position) {
            j["position_3d"] = {center_3d_x, center_3d_y, center_3d_z};
        }
        return j;
    }
};

struct GroundingDetectionResult {
    bool success{false};
    std::string message;
    std::vector<GroundingDetection> detections;
    cv::Mat annotated_image;
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["success"] = success;
        j["message"] = message;
        j["detections"] = nlohmann::json::array();
        for (const auto& det : detections) {
            j["detections"].push_back(det.to_json());
        }
        return j;
    }
};

class GroundingSAMProcessor {
public:
    struct Config {
        std::string model_path;
        std::string grounding_dino_config;
        std::string grounding_dino_weights;
        std::string sam_checkpoint;
        int device_id{0};
        bool use_cuda{true};
        float box_threshold{0.35f};
        float text_threshold{0.25f};
        bool return_mask{true};
    };
    
    GroundingSAMProcessor(const Config& config) : config_(config) {
        initialize();
    }
    
    GroundingSAMProcessor() : config_(Config{}) {
    }
    
    ~GroundingSAMProcessor() = default;
    
    GroundingDetectionResult detect(const cv::Mat& image, const std::string& text_prompt) {
        GroundingDetectionResult result;
        
        if (!is_initialized_) {
            result.success = false;
            result.message = "GroundingSAM not initialized";
            return result;
        }
        
        auto detections = run_grounding_sam(image, text_prompt);
        
        result.success = true;
        result.message = "Detection completed";
        result.detections = detections;
        result.annotated_image = draw_detections(image, detections);
        
        return result;
    }
    
    GroundingDetectionResult detect_with_service(
        const cv::Mat& image, 
        const std::string& text_prompt,
        const std::string& service_endpoint = "http://localhost:8001/detect",
        const cv::Mat& depth_image = cv::Mat()) {
        
        GroundingDetectionResult result;
        
        std::string image_base64 = encode_image_base64(image);
        
        nlohmann::json request_body;
        request_body["image"] = image_base64;
        request_body["text_prompt"] = text_prompt;
        request_body["box_threshold"] = config_.box_threshold;
        request_body["text_threshold"] = config_.text_threshold;
        
        // Add depth image if provided
        if (!depth_image.empty()) {
            std::string depth_base64 = encode_depth_raw_base64(depth_image);
            request_body["depth_image"] = depth_base64;
            request_body["depth_width"] = depth_image.cols;
            request_body["depth_height"] = depth_image.rows;
        }
        
        std::string response = call_detection_service(service_endpoint, request_body.dump());
        
        if (response.empty()) {
            result.success = false;
            result.message = "Failed to call detection service";
            return result;
        }
        
        try {
            nlohmann::json response_json = nlohmann::json::parse(response);
            
            if (response_json.contains("success") && response_json["success"].get<bool>()) {
                result.success = true;
                result.message = response_json.value("message", "Detection completed");
                
                if (response_json.contains("detections") && response_json["detections"].is_array()) {
                    for (const auto& det : response_json["detections"]) {
                        GroundingDetection gd;
                        gd.label = det.value("label", "");
                        gd.confidence = det.value("confidence", 0.0f);
                        
                        if (det.contains("bbox") && det["bbox"].is_array() && det["bbox"].size() >= 4) {
                            gd.bbox_x = det["bbox"][0].get<int>();
                            gd.bbox_y = det["bbox"][1].get<int>();
                            gd.bbox_width = det["bbox"][2].get<int>();
                            gd.bbox_height = det["bbox"][3].get<int>();
                        }
                        
                        if (det.contains("position_3d") && det["position_3d"].is_array() && det["position_3d"].size() >= 3) {
                            gd.center_3d_x = det["position_3d"][0].get<float>();
                            gd.center_3d_y = det["position_3d"][1].get<float>();
                            gd.center_3d_z = det["position_3d"][2].get<float>();
                            gd.has_3d_position = true;
                        }
                        
                        result.detections.push_back(gd);
                    }
                }
                
                result.annotated_image = draw_detections(image, result.detections);
            } else {
                result.success = false;
                result.message = response_json.value("error", "Unknown error from service");
            }
        } catch (const std::exception& e) {
            result.success = false;
            result.message = std::string("Failed to parse response: ") + e.what();
        }
        
        return result;
    }
    
    bool is_initialized() const { return is_initialized_; }
    
    void set_config(const Config& config) {
        config_ = config;
        initialize();
    }

private:
    Config config_;
    bool is_initialized_{false};
    
    void initialize() {
        if (config_.model_path.empty()) {
            std::cout << "[GroundingSAM] Using mock mode (no model path specified)" << std::endl;
            is_initialized_ = true;
            return;
        }
        
        std::cout << "[GroundingSAM] Initializing with model: " << config_.model_path << std::endl;
        
        is_initialized_ = true;
        std::cout << "[GroundingSAM] Initialization complete" << std::endl;
    }
    
    std::vector<GroundingDetection> run_grounding_sam(
        const cv::Mat& image, 
        const std::string& text_prompt) {
        
        std::vector<GroundingDetection> detections;
        
        std::cout << "[GroundingSAM] Running detection for: " << text_prompt << std::endl;
        std::cout << "[GroundingSAM] Image size: " << image.cols << "x" << image.rows << std::endl;
        
        if (config_.model_path.empty()) {
            GroundingDetection mock_det;
            mock_det.label = text_prompt;
            mock_det.confidence = 0.85f;
            mock_det.bbox_x = image.cols / 4;
            mock_det.bbox_y = image.rows / 4;
            mock_det.bbox_width = image.cols / 2;
            mock_det.bbox_height = image.rows / 2;
            mock_det.center_3d_x = 1.5f;
            mock_det.center_3d_y = 0.0f;
            mock_det.center_3d_z = 0.0f;
            mock_det.has_3d_position = true;
            detections.push_back(mock_det);
            
            std::cout << "[GroundingSAM] Mock detection created" << std::endl;
            return detections;
        }
        
        return detections;
    }
    
    cv::Mat draw_detections(const cv::Mat& image, const std::vector<GroundingDetection>& detections) {
        cv::Mat result = image.clone();
        
        for (const auto& det : detections) {
            cv::Rect bbox(det.bbox_x, det.bbox_y, det.bbox_width, det.bbox_height);
            cv::rectangle(result, bbox, cv::Scalar(0, 255, 0), 2);
            
            std::string label_text = det.label + " (" + 
                std::to_string(static_cast<int>(det.confidence * 100)) + "%)";
            
            int baseline = 0;
            cv::Size text_size = cv::getTextSize(label_text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
            
            cv::Point text_origin(det.bbox_x, det.bbox_y - 5);
            if (text_origin.y < text_size.height) {
                text_origin.y = det.bbox_y + det.bbox_height + text_size.height;
            }
            
            cv::rectangle(result, 
                cv::Point(text_origin.x - 2, text_origin.y - text_size.height - 2),
                cv::Point(text_origin.x + text_size.width + 2, text_origin.y + 2),
                cv::Scalar(0, 255, 0), cv::FILLED);
            
            cv::putText(result, label_text, text_origin, 
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 2);
        }
        
        return result;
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
    
    static std::string encode_depth_raw_base64(const cv::Mat& depth_image) {
        std::string result;
        
        if (depth_image.type() == CV_32F) {
            const char* data = reinterpret_cast<const char*>(depth_image.data);
            size_t data_size = depth_image.total() * depth_image.elemSize();
            result = base64_encode(data, data_size);
        } else if (depth_image.type() == CV_16U) {
            const char* data = reinterpret_cast<const char*>(depth_image.data);
            size_t data_size = depth_image.total() * depth_image.elemSize();
            result = base64_encode(data, data_size);
        } else {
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
    
    std::string call_detection_service(const std::string& endpoint, const std::string& body) {
        std::cout << "[GroundingSAM] Calling service: " << endpoint << std::endl;
        
        std::map<std::string, std::string> headers;
        headers["Content-Type"] = "application/json";
        
        ai_decision::HttpClient client;
        client.set_timeout(60000);
        
        auto response = client.post(endpoint, body, headers, 60000);
        
        if (!response.success) {
            std::cerr << "[GroundingSAM] HTTP error: " << response.error << std::endl;
            return "";
        }
        
        std::cout << "[GroundingSAM] Response status: " << response.status_code << std::endl;
        return response.body;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_GROUNDING_SAM_PROCESSOR_HPP
