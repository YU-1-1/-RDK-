#ifndef AI_DECISION_YOLO_INFERENCE_ENGINE_HPP
#define AI_DECISION_YOLO_INFERENCE_ENGINE_HPP

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>

namespace ai_decision {

struct YoloDetection {
    std::string class_name;
    int class_id;
    float confidence;
    
    float bbox_x;
    float bbox_y;
    float bbox_width;
    float bbox_height;
    
    float center_3d_x{0.0f};
    float center_3d_y{0.0f};
    float center_3d_z{0.0f};
    bool has_3d_position{false};
    
    nlohmann::json to_json() const {
        nlohmann::json j;
        j["class_name"] = class_name;
        j["class_id"] = class_id;
        j["confidence"] = confidence;
        j["bbox_x"] = bbox_x;
        j["bbox_y"] = bbox_y;
        j["bbox_width"] = bbox_width;
        j["bbox_height"] = bbox_height;
        j["center_3d_x"] = center_3d_x;
        j["center_3d_y"] = center_3d_y;
        j["center_3d_z"] = center_3d_z;
        j["has_3d_position"] = has_3d_position;
        return j;
    }
};

class YoloInferenceEngine {
public:
    struct Config {
        std::string model_path;
        int input_width{640};
        int input_height{640};
        float confidence_threshold{0.5f};
        float nms_threshold{0.45f};
        int num_classes{80};
        bool use_cuda{false};
    };
    
    YoloInferenceEngine(const Config& config) 
        : config_(config), env_(ORT_LOGGING_LEVEL_WARNING, "YoloInference") {
        initialize();
    }
    
    ~YoloInferenceEngine() = default;
    
    std::vector<YoloDetection> infer(const cv::Mat& image) {
        cv::Mat preprocessed = preprocess(image);
        
        std::vector<float> input_tensor_values;
        input_tensor_values.reserve(config_.input_width * config_.input_height * 3);
        
        for (int c = 0; c < 3; ++c) {
            for (int h = 0; h < config_.input_height; ++h) {
                for (int w = 0; w < config_.input_width; ++w) {
                    input_tensor_values.push_back(
                        preprocessed.at<cv::Vec3f>(h, w)[c]
                    );
                }
            }
        }
        
        std::vector<int64_t> input_shape = {1, 3, config_.input_height, config_.input_width};
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info,
            input_tensor_values.data(),
            input_tensor_values.size(),
            input_shape.data(),
            input_shape.size()
        );
        
        const char* input_names[] = {"images"};
        const char* output_names[] = {"output0"};
        
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            input_names,
            &input_tensor,
            1,
            output_names,
            1
        );
        
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
        
        return postprocess(output_data, output_shape, image.cols, image.rows);
    }
    
    bool is_initialized() const {
        return session_ != nullptr;
    }
    
    static std::vector<std::string> get_coco_classes() {
        return {
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        };
    }

private:
    Config config_;
    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::SessionOptions> session_options_;
    
    void initialize() {
        try {
            session_options_ = std::make_unique<Ort::SessionOptions>();
            session_options_->SetIntraOpNumThreads(4);
            session_options_->SetGraphOptimizationLevel(
                GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
            
            if (config_.use_cuda) {
                OrtCUDAProviderOptions cuda_options;
                session_options_->AppendExecutionProvider_CUDA(cuda_options);
            }
            
            session_ = std::make_unique<Ort::Session>(
                env_, config_.model_path.c_str(), *session_options_);
            
            std::cout << "[YoloInferenceEngine] Model loaded successfully: " 
                      << config_.model_path << std::endl;
        } catch (const Ort::Exception& e) {
            std::cerr << "[YoloInferenceEngine] Failed to load model: " 
                      << e.what() << std::endl;
            throw;
        }
    }
    
    cv::Mat preprocess(const cv::Mat& image) {
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(config_.input_width, config_.input_height));
        
        cv::Mat rgb;
        cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
        
        cv::Mat normalized;
        rgb.convertTo(normalized, CV_32F, 1.0 / 255.0);
        
        return normalized;
    }
    
    std::vector<YoloDetection> postprocess(
        const float* output_data,
        const std::vector<int64_t>& output_shape,
        int original_width,
        int original_height) {
        
        std::vector<YoloDetection> detections;
        
        // YOLOv8 output shape: [1, 84, 8400] where 84 = 4 (bbox) + 80 (classes)
        // Need to transpose from [1, 84, num_preds] to process correctly
        int num_classes = static_cast<int>(output_shape[1]) - 4;
        int num_predictions = static_cast<int>(output_shape[2]);
        
        float x_scale = static_cast<float>(original_width) / config_.input_width;
        float y_scale = static_cast<float>(original_height) / config_.input_height;
        
        std::vector<cv::Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> class_ids;
        
        for (int i = 0; i < num_predictions; ++i) {
            // YOLOv8 output is [1, 84, num_predictions], so data is stored as:
            // [0, i] = x, [1, i] = y, [2, i] = w, [3, i] = h
            // [4+i, i] = class scores for each class
            float x = output_data[i];
            float y = output_data[num_predictions + i];
            float w = output_data[2 * num_predictions + i];
            float h = output_data[3 * num_predictions + i];
            
            float max_conf = 0.0f;
            int max_class_id = 0;
            
            for (int c = 0; c < num_classes; ++c) {
                float conf = output_data[(4 + c) * num_predictions + i];
                if (conf > max_conf) {
                    max_conf = conf;
                    max_class_id = c;
                }
            }
            
            if (max_conf > config_.confidence_threshold) {
                // Debug output
                std::cout << "[DEBUG] Detection " << i << ": x=" << x << ", y=" << y 
                          << ", w=" << w << ", h=" << h << ", conf=" << max_conf 
                          << ", class=" << max_class_id << std::endl;
                
                int left = static_cast<int>((x - w / 2) * x_scale);
                int top = static_cast<int>((y - h / 2) * y_scale);
                int width = static_cast<int>(w * x_scale);
                int height = static_cast<int>(h * y_scale);
                
                std::cout << "[DEBUG] Scaled bbox: left=" << left << ", top=" << top 
                          << ", width=" << width << ", height=" << height << std::endl;
                
                boxes.emplace_back(left, top, width, height);
                confidences.push_back(max_conf);
                class_ids.push_back(max_class_id);
            }
        }
        
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, config_.confidence_threshold, 
                          config_.nms_threshold, indices);
        
        auto coco_classes = get_coco_classes();
        
        for (int idx : indices) {
            YoloDetection det;
            det.class_id = class_ids[idx];
            det.class_name = (det.class_id < static_cast<int>(coco_classes.size())) 
                            ? coco_classes[det.class_id] : "unknown";
            det.confidence = confidences[idx];
            det.bbox_x = boxes[idx].x;
            det.bbox_y = boxes[idx].y;
            det.bbox_width = boxes[idx].width;
            det.bbox_height = boxes[idx].height;
            
            detections.push_back(det);
        }
        
        return detections;
    }
};

} // namespace ai_decision

#endif // AI_DECISION_YOLO_INFERENCE_ENGINE_HPP
