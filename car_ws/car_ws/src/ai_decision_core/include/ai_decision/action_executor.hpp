#ifndef AI_DECISION_ACTION_EXECUTOR_HPP
#define AI_DECISION_ACTION_EXECUTOR_HPP

#include <ai_decision/types.hpp>
#include <ai_decision/grounding_sam_processor.hpp>
#include <ai_decision/semantic_map_manager.hpp>
#include <functional>
#include <memory>
#include <opencv2/opencv.hpp>
#include <iostream>

namespace ai_decision {

class ActionExecutor {
public:
    using ImageProvider = std::function<cv::Mat()>;
    using UserDialogCallback = std::function<std::string(const std::string&)>;
    
    struct Config {
        bool use_grounding_sam_service{false};
        std::string grounding_sam_endpoint;
        float detection_confidence_threshold{0.5f};
        
        Config() : grounding_sam_endpoint("http://localhost:8001/detect") {}
    };
    
    ActionExecutor() 
        : grounding_sam_(std::make_unique<GroundingSAMProcessor>()) {}
    
    ActionExecutor(const Config& config) 
        : config_(config), 
          grounding_sam_(std::make_unique<GroundingSAMProcessor>()) {}
    
    virtual ~ActionExecutor() = default;
    
    void set_scan_callback(std::function<ActionResult()> callback) {
        scan_callback_ = callback;
    }
    
    void set_move_callback(std::function<ActionResult(float)> callback) {
        move_callback_ = callback;
    }
    
    void set_turn_callback(std::function<ActionResult(float)> callback) {
        turn_callback_ = callback;
    }
    
    void set_task_complete_callback(std::function<ActionResult()> callback) {
        task_complete_callback_ = callback;
    }
    
    void set_image_provider(ImageProvider provider) {
        image_provider_ = std::move(provider);
    }
    
    void set_depth_provider(ImageProvider provider) {
        depth_provider_ = std::move(provider);
    }
    
    void set_user_dialog_callback(UserDialogCallback callback) {
        user_dialog_callback_ = std::move(callback);
    }
    
    void set_semantic_map(std::shared_ptr<SemanticMapManager> map) {
        semantic_map_ = map;
    }
    
    void set_grounding_sam_config(const GroundingSAMProcessor::Config& config) {
        grounding_sam_->set_config(config);
    }
    
    virtual ActionResult execute(const Action& action) {
        std::cout << "[ActionExecutor] Executing: " << Action::action_type_to_string(action.type) << std::endl;
        
        switch (action.type) {
            case ActionType::MoveForward:
                return execute_move(action.get_distance_cm());
            case ActionType::MoveBackward:
                return execute_move(-action.get_distance_cm());
            case ActionType::TurnLeft:
                return execute_turn(action.get_angle_deg());
            case ActionType::TurnRight:
                return execute_turn(-action.get_angle_deg());
            case ActionType::Scan:
                return execute_scan();
            case ActionType::DetectObject:
                return execute_detect(action.get_detect_prompt(), action.get_detect_target());
            case ActionType::Dialog:
                return execute_dialog(action.get_dialog_message());
            case ActionType::TaskComplete:
                return execute_task_complete();
            default:
                ActionResult result;
                result.success = false;
                result.message = "Unknown action type";
                return result;
        }
    }
    
    ActionResult execute_scan() {
        if (scan_callback_) {
            return scan_callback_();
        }
        
        ActionResult result;
        result.success = true;
        result.message = "Scan completed (no callback set)";
        
        if (image_provider_) {
            cv::Mat image = image_provider_();
            if (!image.empty()) {
                cv::Mat depth_image;
                if (depth_provider_) {
                    depth_image = depth_provider_();
                }
                
                GroundingDetectionResult detection;
                if (config_.use_grounding_sam_service) {
                    detection = grounding_sam_->detect_with_service(
                        image, 
                        "table . chair . door . desk",
                        config_.grounding_sam_endpoint,
                        depth_image
                    );
                } else {
                    detection = grounding_sam_->detect(image, "table . chair . door . desk");
                }
                
                if (detection.success && !detection.detections.empty()) {
                    ScanResult scan_result;
                    scan_result.scan_id = "scan_" + std::to_string(scan_count_++);
                    scan_result.raw_description = "Detected " + std::to_string(detection.detections.size()) + " objects";
                    
                    for (const auto& det : detection.detections) {
                        ScanObject obj;
                        obj.obj_id = det.label + "_" + std::to_string(static_cast<int>(det.confidence * 100));
                        obj.type = det.label;
                        obj.confidence = det.confidence;
                        if (det.has_3d_position) {
                            obj.position = std::to_string(det.center_3d_x) + "m, " + 
                                          std::to_string(det.center_3d_y) + "m, " + 
                                          std::to_string(det.center_3d_z) + "m";
                            obj.distance = std::to_string(det.center_3d_x) + "m";
                        }
                        scan_result.objects.push_back(obj);
                        
                        if (semantic_map_) {
                            SemanticObject semantic_obj;
                            semantic_obj.id = obj.obj_id;
                            semantic_obj.type = obj.type;
                            semantic_obj.confidence = obj.confidence;
                            if (det.has_3d_position) {
                                semantic_obj.position_x = det.center_3d_x;
                                semantic_obj.position_y = det.center_3d_y;
                                semantic_obj.position_z = det.center_3d_z;
                            }
                            semantic_map_->add_object(semantic_obj);
                        }
                    }
                    
                    result.scan_result = scan_result;
                    result.message = scan_result.raw_description;
                    last_detection_result_ = detection;
                }
            }
        }
        
        return result;
    }
    
    ActionResult execute_detect(const std::string& text_prompt, const std::string& target_object) {
        ActionResult result;
        
        if (!image_provider_) {
            result.success = false;
            result.message = "No image provider set";
            return result;
        }
        
        cv::Mat image = image_provider_();
        if (image.empty()) {
            result.success = false;
            result.message = "Failed to get image";
            return result;
        }
        
        GroundingDetectionResult detection;
        if (config_.use_grounding_sam_service) {
            detection = grounding_sam_->detect_with_service(image, text_prompt, config_.grounding_sam_endpoint);
        } else {
            detection = grounding_sam_->detect(image, text_prompt);
        }
        
        if (!detection.success) {
            result.success = false;
            result.message = detection.message;
            return result;
        }
        
        std::vector<GroundingDetection> filtered_detections;
        for (const auto& det : detection.detections) {
            if (det.confidence >= config_.detection_confidence_threshold) {
                filtered_detections.push_back(det);
            }
        }
        
        if (filtered_detections.empty()) {
            result.success = false;
            result.message = "No " + target_object + " found with sufficient confidence";
            return result;
        }
        
        result.success = true;
        std::ostringstream oss;
        oss << "Found " << filtered_detections.size() << " " << target_object << "(s)";
        for (size_t i = 0; i < filtered_detections.size(); ++i) {
            const auto& det = filtered_detections[i];
            oss << "\n  " << (i+1) << ". " << det.label << " (confidence: " 
                << static_cast<int>(det.confidence * 100) << "%)";
            if (det.has_3d_position) {
                oss << " at (" << det.center_3d_x << "m, " << det.center_3d_y << "m, " << det.center_3d_z << "m)";
            }
        }
        result.message = oss.str();
        
        last_detection_result_ = detection;
        
        if (semantic_map_ && !filtered_detections.empty()) {
            const auto& best = filtered_detections[0];
            SemanticObject obj;
            obj.id = target_object + "_" + std::to_string(detect_count_++);
            obj.type = target_object;
            obj.confidence = best.confidence;
            if (best.has_3d_position) {
                obj.position_x = best.center_3d_x;
                obj.position_y = best.center_3d_y;
                obj.position_z = best.center_3d_z;
            }
            semantic_map_->add_object(obj);
        }
        
        return result;
    }
    
    ActionResult execute_dialog(const std::string& message) {
        ActionResult result;
        result.success = true;
        result.message = "Dialog: " + message;
        
        if (user_dialog_callback_) {
            std::string user_response = user_dialog_callback_(message);
            result.message += " -> User: " + user_response;
        }
        
        return result;
    }
    
    ActionResult execute_move(float distance_cm) {
        if (move_callback_) {
            return move_callback_(distance_cm);
        }
        
        ActionResult result;
        result.success = true;
        result.message = "Moved " + std::to_string(std::abs(distance_cm)) + "cm " + 
                        (distance_cm >= 0 ? "forward" : "backward") + " (no callback set)";
        return result;
    }
    
    ActionResult execute_turn(float angle_deg) {
        if (turn_callback_) {
            return turn_callback_(angle_deg);
        }
        
        ActionResult result;
        result.success = true;
        result.message = "Turned " + std::to_string(std::abs(angle_deg)) + " degrees " + 
                        (angle_deg >= 0 ? "left" : "right") + " (no callback set)";
        return result;
    }
    
    ActionResult execute_task_complete() {
        if (task_complete_callback_) {
            return task_complete_callback_();
        }
        
        ActionResult result;
        result.success = true;
        result.message = "Task completed!";
        return result;
    }
    
    const GroundingDetectionResult& get_last_detection() const { return last_detection_result_; }
    const cv::Mat& get_last_annotated_image() const { return last_annotated_image_; }

private:
    Config config_;
    std::unique_ptr<GroundingSAMProcessor> grounding_sam_;
    std::shared_ptr<SemanticMapManager> semantic_map_;
    
    std::function<ActionResult()> scan_callback_;
    std::function<ActionResult(float)> move_callback_;
    std::function<ActionResult(float)> turn_callback_;
    std::function<ActionResult()> task_complete_callback_;
    
    ImageProvider image_provider_;
    ImageProvider depth_provider_;
    UserDialogCallback user_dialog_callback_;
    
    GroundingDetectionResult last_detection_result_;
    cv::Mat last_annotated_image_;
    int scan_count_{0};
    int detect_count_{0};
};

} // namespace ai_decision

#endif // AI_DECISION_ACTION_EXECUTOR_HPP
