#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <ai_decision_msgs/msg/nav_result.hpp>
#include <fstream>
#include <jsoncpp/json/json.h>
#include <chrono>
#include <cmath>
#include <thread>
#include <mutex>
#include <memory>
#include <std_msgs/msg/string.hpp>
#include <sstream>

#include <std_msgs/msg/empty.hpp>

using NavigateToPose = nav2_msgs::action::NavigateToPose;
using GoalHandleNavigateToPose = rclcpp_action::ClientGoalHandle<NavigateToPose>;

class RelativeGoalNode : public rclcpp::Node {
public:
    RelativeGoalNode() : Node("relative_goal_sender", 
        rclcpp::NodeOptions().parameter_overrides(
            {rclcpp::Parameter("use_sim_time", false)})) {
        
        action_client_ = rclcpp_action::create_client<NavigateToPose>(this, "navigate_to_pose");
        
        subscription_ = this->create_subscription<geometry_msgs::msg::Point>(
            "relative_goal", 10,
            std::bind(&RelativeGoalNode::goal_callback, this, std::placeholders::_1));
        
        nav_target_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/ai_decision/nav_target", 10,
            std::bind(&RelativeGoalNode::nav_target_callback, this, std::placeholders::_1));
            
        cancel_sub_ = this->create_subscription<std_msgs::msg::Empty>(
            "/ai_decision/cancel_nav", 10,
            std::bind(&RelativeGoalNode::cancel_callback, this, std::placeholders::_1));
        
        result_pub_ = this->create_publisher<std_msgs::msg::String>(
            "ai_decision/result", 10);
        
        nav_result_pub_ = this->create_publisher<ai_decision_msgs::msg::NavResult>(
            "/ai_decision/nav_result", 10);
        
        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
        
        package_dir_ = ament_index_cpp::get_package_share_directory("my_nav2_slam_sim");
        json_file_ = package_dir_ + "/navigation_history.json";
        
        RCLCPP_INFO(this->get_logger(), "Waiting for navigate_to_pose action server...");
        while (!action_client_->wait_for_action_server(std::chrono::seconds(1))) {
            if (!rclcpp::ok()) {
                RCLCPP_ERROR(this->get_logger(), "Action server not available, shutting down.");
                return;
            }
            RCLCPP_INFO(this->get_logger(), "Action server not available, waiting...");
        }
        RCLCPP_INFO(this->get_logger(), "Action server connected.");
        
        RCLCPP_INFO(this->get_logger(), "Relative Goal Sender Node Started (Phase 2 Enhanced).");
        RCLCPP_INFO(this->get_logger(), "  Subscribing to /relative_goal (Point) - Legacy");
        RCLCPP_INFO(this->get_logger(), "  Subscribing to /ai_decision/nav_target (PoseStamped) - New");
        RCLCPP_INFO(this->get_logger(), "  Subscribing to /ai_decision/cancel_nav (Empty) - Cancel");
        RCLCPP_INFO(this->get_logger(), "  Publishing to /ai_decision/nav_result (NavResult)");
    }

    void cancel_callback(const std_msgs::msg::Empty::SharedPtr) {
        RCLCPP_INFO(this->get_logger(), "Received cancel request. Cancelling all goals...");
        action_client_->async_cancel_all_goals();
        publish_result("cancelled", "Navigation task cancelled by user");
        publish_nav_result("cancelled", "Navigation cancelled by user", "USER_CANCEL");
    }

    void publish_nav_result(const std::string& status, 
                            const std::string& message,
                            const std::string& error_code = "",
                            double final_x = 0.0,
                            double final_y = 0.0,
                            double final_z = 0.0) {
        ai_decision_msgs::msg::NavResult msg;
        msg.status = status;
        msg.message = message;
        msg.error_code = error_code;
        msg.final_pose_x = static_cast<float>(final_x);
        msg.final_pose_y = static_cast<float>(final_y);
        msg.final_pose_z = static_cast<float>(final_z);
        
        auto now = std::chrono::system_clock::now();
        auto now_time_t = std::chrono::system_clock::to_time_t(now);
        std::ostringstream oss;
        oss << std::put_time(std::localtime(&now_time_t), "%Y-%m-%dT%H:%M:%SZ");
        msg.timestamp = oss.str();
        
        nav_result_pub_->publish(msg);
        RCLCPP_INFO(this->get_logger(), "Published NavResult: status=%s, message=%s", 
                   status.c_str(), message.c_str());
    }

    void publish_result(const std::string& status, const std::string& message) {
        std_msgs::msg::String result_msg;
        Json::Value result_json;
        result_json["status"] = status;
        result_json["message"] = message;
        
        Json::StreamWriterBuilder builder;
        std::unique_ptr<Json::StreamWriter> writer(builder.newStreamWriter());
        std::ostringstream oss;
        writer->write(result_json, &oss);
        result_msg.data = oss.str();
        
        result_pub_->publish(result_msg);
        RCLCPP_INFO(this->get_logger(), "Published result to /ai_decision/result: status=%s, message=%s", 
                   status.c_str(), message.c_str());
    }

private:
    void goal_callback(const geometry_msgs::msg::Point::SharedPtr msg) {
        RCLCPP_INFO(this->get_logger(), "Received relative goal (legacy): x=%.3f, y=%.3f, angle=%.2f", 
                   msg->x, msg->y, msg->z);
        
        auto current_pose = get_current_pose_from_tf();
        
        if (!current_pose) {
            RCLCPP_ERROR(this->get_logger(), "TF not available. Cannot get current pose.");
            publish_nav_result("error", "TF not available", "TF_ERROR");
            return;
        }
        
        auto relative_pose = std::make_shared<geometry_msgs::msg::PoseStamped>();
        relative_pose->header.frame_id = "base_link";
        relative_pose->header.stamp = current_pose->header.stamp;
        
        relative_pose->pose.position.x = msg->x;
        relative_pose->pose.position.y = msg->y;
        relative_pose->pose.position.z = 0.0;
        
        double relative_yaw = msg->z * M_PI / 180.0;
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, relative_yaw);
        relative_pose->pose.orientation = tf2::toMsg(q);
        
        auto goal_pose = transform_pose_to_map(relative_pose);
        
        if (!goal_pose) {
            RCLCPP_ERROR(this->get_logger(), "Failed to transform relative pose to map frame");
            publish_nav_result("error", "Transform failed", "TRANSFORM_ERROR");
            return;
        }
        
        send_navigation_goal(goal_pose, msg, current_pose);
    }
    
    void nav_target_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        RCLCPP_INFO(this->get_logger(), "Received nav_target: frame=%s, x=%.3f, y=%.3f", 
                   msg->header.frame_id.c_str(), msg->pose.position.x, msg->pose.position.y);
        
        auto current_pose = get_current_pose_from_tf();
        
        if (!current_pose) {
            RCLCPP_ERROR(this->get_logger(), "TF not available. Cannot get current pose.");
            publish_nav_result("error", "TF not available", "TF_ERROR");
            return;
        }
        
        std::shared_ptr<geometry_msgs::msg::PoseStamped> goal_pose;
        
        if (msg->header.frame_id == "base_link" || msg->header.frame_id == "") {
            RCLCPP_INFO(this->get_logger(), "Transforming relative goal from base_link to map");
            
            // Revert to original transform logic
            goal_pose = transform_pose_to_map(msg);
            
            if (!goal_pose) {
                RCLCPP_ERROR(this->get_logger(), "Failed to transform relative pose to map frame");
                publish_nav_result("error", "Transform failed", "TRANSFORM_ERROR");
                return;
            }
        } else if (msg->header.frame_id == "map") {
            RCLCPP_INFO(this->get_logger(), "Using absolute map coordinates");
            goal_pose = msg;
        } else {
            // ... existing else block ...
            RCLCPP_WARN(this->get_logger(), "Unknown frame_id: %s, attempting transform", 
                       msg->header.frame_id.c_str());
            goal_pose = transform_pose_to_map(msg);
            
            if (!goal_pose) {
                RCLCPP_ERROR(this->get_logger(), "Failed to transform pose from %s to map", 
                           msg->header.frame_id.c_str());
                publish_nav_result("error", "Transform failed for frame: " + msg->header.frame_id, 
                                 "TRANSFORM_ERROR");
                return;
            }
        }
        
        send_navigation_goal_v2(goal_pose, current_pose);
    }
    
    std::shared_ptr<geometry_msgs::msg::PoseStamped> get_current_pose_from_tf() {
        try {
            auto current_time = this->now();
            auto transform = tf_buffer_->lookupTransform(
                "map", "base_link",
                current_time,
                std::chrono::seconds(1));
            
            auto pose_stamped = std::make_shared<geometry_msgs::msg::PoseStamped>();
            pose_stamped->header.stamp = current_time;
            pose_stamped->header.frame_id = "map";
            pose_stamped->pose.position.x = transform.transform.translation.x;
            pose_stamped->pose.position.y = transform.transform.translation.y;
            pose_stamped->pose.position.z = transform.transform.translation.z;
            pose_stamped->pose.orientation = transform.transform.rotation;
            
            return pose_stamped;
        } catch (const std::exception& e) {
            RCLCPP_WARN(this->get_logger(), "Failed to get pose from TF: %s", e.what());
            return nullptr;
        }
    }
    
    std::shared_ptr<geometry_msgs::msg::PoseStamped> transform_pose_to_map(
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& pose_stamped) {
        try {
            auto current_time = this->now();
            auto transform = tf_buffer_->lookupTransform(
                "map", pose_stamped->header.frame_id,
                current_time,
                std::chrono::seconds(1));
            
            auto transformed_pose = std::make_shared<geometry_msgs::msg::PoseStamped>();
            transformed_pose->header.stamp = current_time;
            transformed_pose->header.frame_id = "map";
            
            double t_x = transform.transform.translation.x;
            double t_y = transform.transform.translation.y;
            double t_z = transform.transform.translation.z;
            
            tf2::Quaternion q_transform;
            tf2::fromMsg(transform.transform.rotation, q_transform);
            double yaw_transform = tf2::getYaw(q_transform);
            
            double x = pose_stamped->pose.position.x;
            double y = pose_stamped->pose.position.y;
            double z = pose_stamped->pose.position.z;
            
            tf2::Quaternion q_pose;
            tf2::fromMsg(pose_stamped->pose.orientation, q_pose);
            double yaw_pose = tf2::getYaw(q_pose);
            
            double transformed_x = t_x + x * std::cos(yaw_transform) - y * std::sin(yaw_transform);
            double transformed_y = t_y + x * std::sin(yaw_transform) + y * std::cos(yaw_transform);
            double transformed_z = t_z + z;
            
            double transformed_yaw = yaw_transform + yaw_pose;
            
            tf2::Quaternion q_transformed;
            q_transformed.setRPY(0.0, 0.0, transformed_yaw);
            
            transformed_pose->pose.position.x = transformed_x;
            transformed_pose->pose.position.y = transformed_y;
            transformed_pose->pose.position.z = transformed_z;
            transformed_pose->pose.orientation = tf2::toMsg(q_transformed);
            
            return transformed_pose;
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to transform pose: %s", e.what());
            return nullptr;
        }
    }
    
    void send_navigation_goal(
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& goal_pose,
        const geometry_msgs::msg::Point::SharedPtr& relative_goal,
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& current_pose) {
        
        auto goal_msg = NavigateToPose::Goal();
        goal_msg.pose = *goal_pose;
        
        tf2::Quaternion q_current;
        tf2::fromMsg(current_pose->pose.orientation, q_current);
        double current_yaw = tf2::getYaw(q_current);
        
        tf2::Quaternion q_goal;
        tf2::fromMsg(goal_pose->pose.orientation, q_goal);
        double goal_yaw = tf2::getYaw(q_goal);
        
        Json::Value record;
        record["timestamp"] = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count() / 1000.0;
        record["current_pose"]["x"] = current_pose->pose.position.x;
        record["current_pose"]["y"] = current_pose->pose.position.y;
        record["current_pose"]["yaw"] = current_yaw * 180.0 / M_PI;
        record["relative_goal"]["x"] = relative_goal->x;
        record["relative_goal"]["y"] = relative_goal->y;
        record["relative_goal"]["z"] = relative_goal->z;
        record["absolute_goal"]["x"] = goal_pose->pose.position.x;
        record["absolute_goal"]["y"] = goal_pose->pose.position.y;
        record["absolute_goal"]["yaw"] = goal_yaw * 180.0 / M_PI;
        
        auto send_goal_options = rclcpp_action::Client<NavigateToPose>::SendGoalOptions();
        send_goal_options.feedback_callback = 
            [this, record](GoalHandleNavigateToPose::SharedPtr, 
                           const std::shared_ptr<const NavigateToPose::Feedback> feedback) {
                if (feedback->estimated_time_remaining.sec > 0 || 
                    feedback->estimated_time_remaining.nanosec > 1000000000) {
                    double eta = feedback->estimated_time_remaining.sec + 
                                 feedback->estimated_time_remaining.nanosec / 1e9;
                    if (eta > 1.0) {
                        RCLCPP_INFO(this->get_logger(), 
                                   "Estimated time of arrival: %.0f seconds.", eta);
                    }
                }
            };
        send_goal_options.goal_response_callback = 
            [this, record](std::shared_ptr<GoalHandleNavigateToPose> goal_handle) {
                if (!goal_handle) {
                    RCLCPP_INFO(this->get_logger(), "Goal rejected :(");
                    return;
                }
                RCLCPP_INFO(this->get_logger(), "Goal accepted :)");
            };
        send_goal_options.result_callback = 
            [this, record, goal_pose](const GoalHandleNavigateToPose::WrappedResult& result) {
                switch (result.code) {
                    case rclcpp_action::ResultCode::SUCCEEDED:
                        RCLCPP_INFO(this->get_logger(), "SUCCESS: Goal reached!");
                        save_to_json(record);
                        publish_result("completed", "Movement completed successfully");
                        publish_nav_result("completed", 
                                         "Navigation completed successfully",
                                         "",
                                         goal_pose->pose.position.x,
                                         goal_pose->pose.position.y,
                                         goal_pose->pose.position.z);
                        break;
                    case rclcpp_action::ResultCode::ABORTED:
                        RCLCPP_INFO(this->get_logger(), "ABORTED: Goal was aborted!");
                        publish_result("error", "Movement aborted");
                        publish_nav_result("error", "Navigation aborted", "NAVIGATION_FAILED");
                        break;
                    case rclcpp_action::ResultCode::CANCELED:
                        RCLCPP_INFO(this->get_logger(), "CANCELED: Goal was canceled!");
                        publish_result("error", "Movement canceled");
                        publish_nav_result("error", "Navigation canceled", "NAVIGATION_CANCELED");
                        break;
                    default:
                        RCLCPP_INFO(this->get_logger(), "UNKNOWN: Goal returned unknown status!");
                        publish_result("error", "Unknown status");
                        publish_nav_result("error", "Unknown navigation status", "UNKNOWN_ERROR");
                        break;
                }
            };
        
        action_client_->async_send_goal(goal_msg, send_goal_options);
    }
    
    void send_navigation_goal_v2(
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& goal_pose,
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& current_pose) {
        
        auto goal_msg = NavigateToPose::Goal();
        goal_msg.pose = *goal_pose;
        
        tf2::Quaternion q_current;
        tf2::fromMsg(current_pose->pose.orientation, q_current);
        double current_yaw = tf2::getYaw(q_current);
        
        tf2::Quaternion q_goal;
        tf2::fromMsg(goal_pose->pose.orientation, q_goal);
        double goal_yaw = tf2::getYaw(q_goal);
        
        Json::Value record;
        record["timestamp"] = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count() / 1000.0;
        record["source"] = "ai_decision_nav_target";
        record["current_pose"]["x"] = current_pose->pose.position.x;
        record["current_pose"]["y"] = current_pose->pose.position.y;
        record["current_pose"]["yaw"] = current_yaw * 180.0 / M_PI;
        record["absolute_goal"]["x"] = goal_pose->pose.position.x;
        record["absolute_goal"]["y"] = goal_pose->pose.position.y;
        record["absolute_goal"]["yaw"] = goal_yaw * 180.0 / M_PI;
        
        RCLCPP_INFO(this->get_logger(), "Sending nav goal: (%.2f, %.2f) yaw=%.1f", 
                   goal_pose->pose.position.x, goal_pose->pose.position.y, 
                   goal_yaw * 180.0 / M_PI);
        
        auto send_goal_options = rclcpp_action::Client<NavigateToPose>::SendGoalOptions();
        send_goal_options.feedback_callback = 
            [this](GoalHandleNavigateToPose::SharedPtr, 
                   const std::shared_ptr<const NavigateToPose::Feedback> feedback) {
                if (feedback->estimated_time_remaining.sec > 0 || 
                    feedback->estimated_time_remaining.nanosec > 1000000000) {
                    double eta = feedback->estimated_time_remaining.sec + 
                                 feedback->estimated_time_remaining.nanosec / 1e9;
                    if (eta > 1.0) {
                        RCLCPP_DEBUG(this->get_logger(), 
                                   "ETA: %.0f seconds.", eta);
                    }
                }
            };
        send_goal_options.goal_response_callback = 
            [this](std::shared_ptr<GoalHandleNavigateToPose> goal_handle) {
                if (!goal_handle) {
                    RCLCPP_ERROR(this->get_logger(), "Goal rejected by action server");
                    publish_nav_result("error", "Goal rejected by Nav2", "GOAL_REJECTED");
                    return;
                }
                RCLCPP_INFO(this->get_logger(), "Goal accepted by Nav2");
            };
        send_goal_options.result_callback = 
            [this, record, goal_pose](const GoalHandleNavigateToPose::WrappedResult& result) {
                switch (result.code) {
                    case rclcpp_action::ResultCode::SUCCEEDED:
                        RCLCPP_INFO(this->get_logger(), "[NavResult] SUCCESS: Goal reached at (%.2f, %.2f)!",
                                   goal_pose->pose.position.x, goal_pose->pose.position.y);
                        save_to_json(record);
                        publish_nav_result("completed", 
                                         "Navigation completed successfully",
                                         "",
                                         goal_pose->pose.position.x,
                                         goal_pose->pose.position.y,
                                         goal_pose->pose.position.z);
                        break;
                    case rclcpp_action::ResultCode::ABORTED:
                        RCLCPP_ERROR(this->get_logger(), "[NavResult] ABORTED: Goal was aborted!");
                        publish_nav_result("error", "Navigation aborted by Nav2", "NAVIGATION_FAILED");
                        break;
                    case rclcpp_action::ResultCode::CANCELED:
                        RCLCPP_WARN(this->get_logger(), "[NavResult] CANCELED: Goal was canceled!");
                        publish_nav_result("error", "Navigation canceled", "NAVIGATION_CANCELED");
                        break;
                    default:
                        RCLCPP_ERROR(this->get_logger(), "[NavResult] UNKNOWN: Unknown result code!");
                        publish_nav_result("error", "Unknown navigation status", "UNKNOWN_ERROR");
                        break;
                }
            };
        
        action_client_->async_send_goal(goal_msg, send_goal_options);
    }
    
    void save_to_json(Json::Value record) {
        std::lock_guard<std::mutex> lock(json_mutex_);
        navigation_history_.append(record);
        
        try {
            Json::StreamWriterBuilder builder;
            builder["indentation"] = "  ";
            std::unique_ptr<Json::StreamWriter> writer(builder.newStreamWriter());
            
            std::ofstream file(json_file_);
            writer->write(navigation_history_, &file);
            file.close();
            RCLCPP_DEBUG(this->get_logger(), "Saved navigation record to %s", json_file_.c_str());
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to save to JSON: %s", e.what());
        }
    }
    
    rclcpp_action::Client<NavigateToPose>::SharedPtr action_client_;
    rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr subscription_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr nav_target_sub_;
    rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_pub_;
    rclcpp::Publisher<ai_decision_msgs::msg::NavResult>::SharedPtr nav_result_pub_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    
    std::string package_dir_;
    std::string json_file_;
    Json::Value navigation_history_;
    std::mutex json_mutex_;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    
    auto node = std::make_shared<RelativeGoalNode>();
    
    rclcpp::spin(node);
    
    rclcpp::shutdown();
    return 0;
}