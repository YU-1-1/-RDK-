#ifndef AI_DECISION_YOLO_DETECTION_NODE_HPP
#define AI_DECISION_YOLO_DETECTION_NODE_HPP

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <ai_decision_msgs/msg/yolo_detection.hpp>
#include <ai_decision_msgs/msg/yolo_detections.hpp>
#include <ai_decision_msgs/msg/coverage_grid.hpp>
#include <ai_decision/yolo_inference_engine.hpp>
#include <ai_decision/semantic_map_manager_v2.hpp>
#include <ai_decision/coverage_layer.hpp>

namespace ai_decision_ros {

class YoloDetectionNode : public rclcpp::Node {
public:
    explicit YoloDetectionNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
    ~YoloDetectionNode();

private:
    void synchronized_callback(
        const sensor_msgs::msg::Image::ConstSharedPtr& rgb_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr& depth_msg,
        const sensor_msgs::msg::CameraInfo::ConstSharedPtr& camera_info_msg);
    
    void camera_info_callback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    
    std::vector<ai_decision::YoloDetection> convert_2d_to_3d(
        const std::vector<ai_decision::YoloDetection>& detections_2d,
        const cv::Mat& depth_image,
        const sensor_msgs::msg::CameraInfo& camera_info);
    
    void transform_to_map_frame(
        std::vector<ai_decision::YoloDetection>& detections,
        const std_msgs::msg::Header& header);
    
    void update_coverage_layer(const std::vector<ai_decision::YoloDetection>& detections);
    
    void publish_detections(
        const std::vector<ai_decision::YoloDetection>& detections,
        const std_msgs::msg::Header& header,
        double inference_time_ms);
    
    void publish_visualization(
        const std::vector<ai_decision::YoloDetection>& detections,
        const sensor_msgs::msg::Image::ConstSharedPtr& rgb_msg);
    
    std::string model_path_;
    double confidence_threshold_;
    double nms_threshold_;
    int input_width_;
    int input_height_;
    
    std::shared_ptr<ai_decision::YoloInferenceEngine> yolo_engine_;
    std::shared_ptr<ai_decision::SemanticMapManagerV2> semantic_map_manager_;
    std::shared_ptr<ai_decision::CoverageLayer> coverage_layer_;
    
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    
    message_filters::Subscriber<sensor_msgs::msg::Image> rgb_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> depth_sub_;
    message_filters::Subscriber<sensor_msgs::msg::CameraInfo> camera_info_sub_;
    
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::Image, 
        sensor_msgs::msg::Image,
        sensor_msgs::msg::CameraInfo>;
    
    std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> synchronizer_;
    
    rclcpp::Publisher<ai_decision_msgs::msg::YoloDetections>::SharedPtr detections_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr visualization_pub_;
    rclcpp::Publisher<ai_decision_msgs::msg::CoverageGrid>::SharedPtr coverage_pub_;
    
    sensor_msgs::msg::CameraInfo::SharedPtr latest_camera_info_;
    
    std::mutex camera_info_mutex_;
    
    double camera_horizontal_fov_;
    double camera_vertical_fov_;
    double camera_near_plane_;
    double camera_far_plane_;
};

} // namespace ai_decision_ros

#endif // AI_DECISION_YOLO_DETECTION_NODE_HPP
