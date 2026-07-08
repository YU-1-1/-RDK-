#include <ai_decision_ros/yolo_detection_node.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <cmath>

namespace ai_decision_ros {

YoloDetectionNode::YoloDetectionNode(const rclcpp::NodeOptions& options)
    : Node("yolo_detection_node", options) {
    
    model_path_ = declare_parameter("model_path", "");
    confidence_threshold_ = declare_parameter("confidence_threshold", 0.5);
    nms_threshold_ = declare_parameter("nms_threshold", 0.45);
    input_width_ = declare_parameter("input_width", 640);
    input_height_ = declare_parameter("input_height", 640);
    
    camera_horizontal_fov_ = declare_parameter("camera_horizontal_fov", 1.047);
    camera_vertical_fov_ = declare_parameter("camera_vertical_fov", 0.785);
    camera_near_plane_ = declare_parameter("camera_near_plane", 0.1);
    camera_far_plane_ = declare_parameter("camera_far_plane", 5.0);
    
    if (model_path_.empty()) {
        try {
            std::string pkg_share = ament_index_cpp::get_package_share_directory("ai_decision_core");
            model_path_ = pkg_share + "/models/yolov8n.onnx";
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "Failed to find ai_decision_core package: %s", e.what());
            model_path_ = "models/yolov8n.onnx";
        }
    }
    
    try {
        ai_decision::YoloInferenceEngine::Config config;
        config.model_path = model_path_;
        config.input_width = input_width_;
        config.input_height = input_height_;
        config.confidence_threshold = static_cast<float>(confidence_threshold_);
        config.nms_threshold = static_cast<float>(nms_threshold_);
        config.use_cuda = false;
        
        yolo_engine_ = std::make_shared<ai_decision::YoloInferenceEngine>(config);
        RCLCPP_INFO(get_logger(), "YOLO engine initialized successfully");
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Failed to initialize YOLO engine: %s", e.what());
        throw;
    }
    
    semantic_map_manager_ = std::make_shared<ai_decision::SemanticMapManagerV2>();
    coverage_layer_ = std::make_shared<ai_decision::CoverageLayer>();
    
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    
    std::string rgb_topic = declare_parameter("rgb_topic", "/camera/color/image_raw");
    std::string depth_topic = declare_parameter("depth_topic", "/camera/depth/image_raw");
    std::string camera_info_topic = declare_parameter("camera_info_topic", "/camera/color/camera_info");
    
    rgb_sub_.subscribe(this, rgb_topic);
    depth_sub_.subscribe(this, depth_topic);
    camera_info_sub_.subscribe(this, camera_info_topic);
    
    synchronizer_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(10), rgb_sub_, depth_sub_, camera_info_sub_);
    
    synchronizer_->registerCallback(&YoloDetectionNode::synchronized_callback, this);
    
    detections_pub_ = create_publisher<ai_decision_msgs::msg::YoloDetections>(
        "/ai_decision/yolo_detections", 10);
    
    visualization_pub_ = create_publisher<sensor_msgs::msg::Image>(
        "/ai_decision/yolo_visualization", 10);
    
    coverage_pub_ = create_publisher<ai_decision_msgs::msg::CoverageGrid>(
        "/ai_decision/coverage_grid", 10);
    
    RCLCPP_INFO(get_logger(), "YOLO Detection Node started");
    RCLCPP_INFO(get_logger(), "  Model path: %s", model_path_.c_str());
    RCLCPP_INFO(get_logger(), "  RGB topic: %s", rgb_topic.c_str());
    RCLCPP_INFO(get_logger(), "  Depth topic: %s", depth_topic.c_str());
    RCLCPP_INFO(get_logger(), "  Confidence threshold: %.2f", confidence_threshold_);
}

YoloDetectionNode::~YoloDetectionNode() = default;

void YoloDetectionNode::synchronized_callback(
    const sensor_msgs::msg::Image::ConstSharedPtr& rgb_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& depth_msg,
    const sensor_msgs::msg::CameraInfo::ConstSharedPtr& camera_info_msg) {
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        cv_bridge::CvImagePtr rgb_ptr = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::BGR8);
        cv_bridge::CvImagePtr depth_ptr = cv_bridge::toCvCopy(depth_msg, sensor_msgs::image_encodings::TYPE_16UC1);
        
        std::vector<ai_decision::YoloDetection> detections_2d = yolo_engine_->infer(rgb_ptr->image);
        
        std::vector<ai_decision::YoloDetection> detections_3d = convert_2d_to_3d(
            detections_2d, depth_ptr->image, *camera_info_msg);
        
        transform_to_map_frame(detections_3d, rgb_msg->header);
        
        for (const auto& det : detections_3d) {
            if (det.has_3d_position) {
                semantic_map_manager_->add_detection(
                    det.class_name,
                    det.center_3d_x,
                    det.center_3d_y,
                    det.center_3d_z,
                    det.confidence
                );
            }
        }
        
        update_coverage_layer(detections_3d);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        double inference_time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
        
        publish_detections(detections_3d, rgb_msg->header, inference_time_ms);
        publish_visualization(detections_3d, rgb_msg);
        
        RCLCPP_DEBUG(get_logger(), "Detected %zu objects in %.2f ms", 
                    detections_3d.size(), inference_time_ms);
        
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Error in synchronized_callback: %s", e.what());
    }
}

std::vector<ai_decision::YoloDetection> YoloDetectionNode::convert_2d_to_3d(
    const std::vector<ai_decision::YoloDetection>& detections_2d,
    const cv::Mat& depth_image,
    const sensor_msgs::msg::CameraInfo& camera_info) {
    
    std::vector<ai_decision::YoloDetection> detections_3d;
    
    double fx = camera_info.k[0];
    double fy = camera_info.k[4];
    double cx = camera_info.k[2];
    double cy = camera_info.k[5];
    
    for (const auto& det_2d : detections_2d) {
        ai_decision::YoloDetection det_3d = det_2d;
        
        int center_x = static_cast<int>(det_2d.bbox_x + det_2d.bbox_width / 2.0f);
        int center_y = static_cast<int>(det_2d.bbox_y + det_2d.bbox_height / 2.0f);
        
        if (center_x >= 0 && center_x < static_cast<int>(depth_image.cols) &&
            center_y >= 0 && center_y < static_cast<int>(depth_image.rows)) {
            
            uint16_t depth_value = depth_image.at<uint16_t>(center_y, center_x);
            
            if (depth_value > 0) {
                double z = depth_value / 1000.0;
                
                double x = (center_x - cx) * z / fx;
                double y = (center_y - cy) * z / fy;
                
                det_3d.center_3d_x = static_cast<float>(x);
                det_3d.center_3d_y = static_cast<float>(y);
                det_3d.center_3d_z = static_cast<float>(z);
                det_3d.has_3d_position = true;
            }
        }
        
        detections_3d.push_back(det_3d);
    }
    
    return detections_3d;
}

void YoloDetectionNode::transform_to_map_frame(
    std::vector<ai_decision::YoloDetection>& detections,
    const std_msgs::msg::Header& header) {
    
    try {
        auto transform = tf_buffer_->lookupTransform(
            "map", header.frame_id, header.stamp, rclcpp::Duration::from_seconds(0.1));
        
        for (auto& det : detections) {
            if (det.has_3d_position) {
                geometry_msgs::msg::PointStamped point_camera;
                point_camera.header = header;
                point_camera.point.x = det.center_3d_x;
                point_camera.point.y = det.center_3d_y;
                point_camera.point.z = det.center_3d_z;
                
                geometry_msgs::msg::PointStamped point_map;
                tf2::doTransform(point_camera, point_map, transform);
                
                det.center_3d_x = static_cast<float>(point_map.point.x);
                det.center_3d_y = static_cast<float>(point_map.point.y);
                det.center_3d_z = static_cast<float>(point_map.point.z);
            }
        }
    } catch (const tf2::TransformException& e) {
        RCLCPP_WARN(get_logger(), "Could not transform to map frame: %s", e.what());
    }
}

void YoloDetectionNode::update_coverage_layer(
    const std::vector<ai_decision::YoloDetection>& detections) {
    
    try {
        auto transform = tf_buffer_->lookupTransform(
            "map", "base_link", tf2::TimePointZero);
        
        ai_decision::CameraFrustum frustum;
        frustum.origin_x = transform.transform.translation.x;
        frustum.origin_y = transform.transform.translation.y;
        frustum.origin_z = transform.transform.translation.z;
        
        tf2::Quaternion q;
        tf2::fromMsg(transform.transform.rotation, q);
        tf2::Matrix3x3 m(q);
        double roll, pitch, yaw;
        m.getRPY(roll, pitch, yaw);
        
        frustum.yaw = yaw;
        frustum.pitch = pitch;
        frustum.horizontal_fov = camera_horizontal_fov_;
        frustum.vertical_fov = camera_vertical_fov_;
        frustum.near_plane = camera_near_plane_;
        frustum.far_plane = camera_far_plane_;
        
        coverage_layer_->update_from_frustum(frustum);
        
        semantic_map_manager_->apply_confidence_decay_for_unseen(frustum);
        
    } catch (const tf2::TransformException& e) {
        RCLCPP_WARN(get_logger(), "Could not get robot pose for coverage update: %s", e.what());
    }
}

void YoloDetectionNode::publish_detections(
    const std::vector<ai_decision::YoloDetection>& detections,
    const std_msgs::msg::Header& header,
    double inference_time_ms) {
    
    ai_decision_msgs::msg::YoloDetections msg;
    msg.header = header;
    msg.total_detections = static_cast<int>(detections.size());
    msg.inference_time_ms = static_cast<float>(inference_time_ms);
    
    for (const auto& det : detections) {
        ai_decision_msgs::msg::YoloDetection det_msg;
        det_msg.header = header;
        det_msg.class_name = det.class_name;
        det_msg.class_id = det.class_id;
        det_msg.confidence = det.confidence;
        det_msg.bbox_center_x = det.bbox_x + det.bbox_width / 2.0f;
        det_msg.bbox_center_y = det.bbox_y + det.bbox_height / 2.0f;
        det_msg.bbox_width = det.bbox_width;
        det_msg.bbox_height = det.bbox_height;
        
        if (det.has_3d_position) {
            det_msg.position_x = det.center_3d_x;
            det_msg.position_y = det.center_3d_y;
            det_msg.position_z = det.center_3d_z;
            det_msg.has_3d_position = true;
            
            det_msg.map_x = det.center_3d_x;
            det_msg.map_y = det.center_3d_y;
            det_msg.map_z = det.center_3d_z;
            det_msg.has_map_position = true;
        }
        
        msg.detections.push_back(det_msg);
    }
    
    detections_pub_->publish(msg);
}

void YoloDetectionNode::publish_visualization(
    const std::vector<ai_decision::YoloDetection>& detections,
    const sensor_msgs::msg::Image::ConstSharedPtr& rgb_msg) {
    
    try {
        cv_bridge::CvImagePtr vis_ptr = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::BGR8);
        
        for (const auto& det : detections) {
            cv::rectangle(
                vis_ptr->image,
                cv::Point(static_cast<int>(det.bbox_x), static_cast<int>(det.bbox_y)),
                cv::Point(static_cast<int>(det.bbox_x + det.bbox_width),
                         static_cast<int>(det.bbox_y + det.bbox_height)),
                cv::Scalar(0, 255, 0), 2);
            
            std::string label = det.class_name + " " + 
                               std::to_string(static_cast<int>(det.confidence * 100)) + "%";
            
            int baseline = 0;
            cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
            
            cv::rectangle(
                vis_ptr->image,
                cv::Point(static_cast<int>(det.bbox_x), 
                         static_cast<int>(det.bbox_y - label_size.height - 10)),
                cv::Point(static_cast<int>(det.bbox_x + label_size.width),
                         static_cast<int>(det.bbox_y)),
                cv::Scalar(0, 255, 0), cv::FILLED);
            
            cv::putText(
                vis_ptr->image,
                label,
                cv::Point(static_cast<int>(det.bbox_x), static_cast<int>(det.bbox_y - 5)),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
            
            if (det.has_3d_position) {
                std::stringstream ss;
                ss << std::fixed << std::setprecision(2) 
                   << "3D: (" << det.center_3d_x << ", " << det.center_3d_y << ", " << det.center_3d_z << ")";
                
                cv::putText(
                    vis_ptr->image,
                    ss.str(),
                    cv::Point(static_cast<int>(det.bbox_x), 
                             static_cast<int>(det.bbox_y + det.bbox_height + 15)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 0), 1);
            }
        }
        
        auto image_msg = vis_ptr->toImageMsg();
        visualization_pub_->publish(*image_msg);
        
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Error in publish_visualization: %s", e.what());
    }
}

} // namespace ai_decision_ros

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(ai_decision_ros::YoloDetectionNode)
