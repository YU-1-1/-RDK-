#include "ai_decision_ros/decision_node.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <sstream>
#include <ctime>
#include <cmath>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <curl/curl.h>

namespace ai_decision_ros {

AIDecisionNode::AIDecisionNode(const rclcpp::NodeOptions& options)
    : Node("ai_decision_node", options)
    , memory_(std::make_unique<SemanticMemory>())
    , coverage_layer_(std::make_unique<CoverageLayer>())
{
    RCLCPP_INFO(get_logger(), "Initializing AI Decision Node...");
    
    auto config = ai_decision::Config::instance();
    config->load_from_env();
    config->api_key = declare_parameter<std::string>("api_key", config->api_key);
    config->backend = declare_parameter<std::string>("backend", config->backend);
    
    RCLCPP_INFO(get_logger(), "Backend: %s, API Key: %s", 
               config->backend.c_str(), config->api_key.empty() ? "NO" : "YES");
    
    llm_service_ = std::make_shared<ai_decision::LLMService>();
    vision_processor_ = std::make_shared<ai_decision::VisionProcessor>();
    
    auto prompt_manager = ai_decision::PromptManager::instance();
    std::string prompts_dir = ament_index_cpp::get_package_share_directory("ai_decision_core") + "/prompts";
    prompt_manager->load_prompts(prompts_dir);
    
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "/camera/color/image_raw", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::Image::SharedPtr msg) { image_callback(msg); });
    
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
        "/camera/depth/image_rect_raw", rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::Image::SharedPtr msg) { depth_callback(msg); });
    
    instruction_sub_ = create_subscription<std_msgs::msg::String>(
        "/ai_decision/instruction", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) { instruction_callback(msg); });
    
    user_response_sub_ = create_subscription<std_msgs::msg::String>(
        "/ai_decision/user_response", 10,
        [this](const std_msgs::msg::String::SharedPtr msg) { user_response_callback(msg); });
    
    cancel_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/ai_decision/cancel", 10,
        [this](const std_msgs::msg::Empty::SharedPtr) { cancel_callback(nullptr); });
    
    pause_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/ai_decision/pause_task", 10,
        [this](const std_msgs::msg::Empty::SharedPtr msg) { pause_callback(msg); });
    
    resume_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/ai_decision/resume_task", 10,
        [this](const std_msgs::msg::Empty::SharedPtr msg) { resume_callback(msg); });
    
    nav_result_sub_ = create_subscription<ai_decision_msgs::msg::NavResult>(
        "/ai_decision/nav_result", 10,
        [this](const ai_decision_msgs::msg::NavResult::SharedPtr msg) { nav_result_callback(msg); });
    
    map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
        "/map", rclcpp::QoS(10).transient_local().reliable(),
        [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) { map_callback(msg); });
    
    relative_goal_pub_ = create_publisher<geometry_msgs::msg::Point>("/relative_goal", 10);
    nav_target_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/ai_decision/nav_target", 10);
    ask_user_pub_ = create_publisher<std_msgs::msg::String>("/ai_decision/ask_user", 10);
    task_status_pub_ = create_publisher<ai_decision_msgs::msg::TaskStatus>("/ai_decision/task_status", 10);
    coverage_grid_pub_ = create_publisher<ai_decision_msgs::msg::CoverageGrid>("/ai_decision/coverage_grid", rclcpp::QoS(10).transient_local());
    coverage_map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/ai_decision/coverage_map", rclcpp::QoS(10).transient_local());
    frontier_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/ai_decision/frontier_markers", 10);
    semantic_map_pub_ = create_publisher<ai_decision_msgs::msg::SemanticMap>("/ai_decision/semantic_map", rclcpp::QoS(10).transient_local());
    
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
    
    decision_thread_ = std::thread(&AIDecisionNode::decision_worker, this);
    
    RCLCPP_INFO(get_logger(), "AI Decision Node initialized");
}

AIDecisionNode::~AIDecisionNode() {
    running_ = false;
    queue_cv_.notify_all();
    user_response_cv_.notify_all();
    if (decision_thread_.joinable()) {
        decision_thread_.join();
    }
}

void AIDecisionNode::image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (!msg || msg->data.empty()) {
        RCLCPP_WARN(get_logger(), "Received empty image message");
        return;
    }
    
    std::lock_guard<std::mutex> lock(image_mutex_);
    try {
        cv_bridge::CvImagePtr cv_ptr;
        
        // Auto-detect image encoding
        if (msg->encoding == sensor_msgs::image_encodings::RGB8) {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::RGB8);
            if (cv_ptr && !cv_ptr->image.empty()) {
                cv::cvtColor(cv_ptr->image, latest_image_, cv::COLOR_RGB2BGR);
            }
        } else if (msg->encoding == sensor_msgs::image_encodings::BGR8) {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
            if (cv_ptr && !cv_ptr->image.empty()) {
                latest_image_ = cv_ptr->image.clone();
            }
        } else if (msg->encoding == sensor_msgs::image_encodings::MONO8 ||
                   msg->encoding == sensor_msgs::image_encodings::MONO16) {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::MONO8);
            if (cv_ptr && !cv_ptr->image.empty()) {
                cv::cvtColor(cv_ptr->image, latest_image_, cv::COLOR_GRAY2BGR);
            }
        } else {
            // Try BGR8 as fallback
            cv_ptr = cv_bridge::toCvCopy(msg, "bgr8");
            if (cv_ptr && !cv_ptr->image.empty()) {
                latest_image_ = cv_ptr->image.clone();
            }
        }
        
        // Validate the converted image
        if (!latest_image_.empty() && latest_image_.cols > 0 && latest_image_.rows > 0) {
            has_image_ = true;
            last_image_time_ = now();
        } else {
            RCLCPP_WARN(get_logger(), "Converted image is invalid (encoding: %s)", msg->encoding.c_str());
            has_image_ = false;
        }
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(get_logger(), "CV Bridge error: %s (encoding: %s)", e.what(), msg->encoding.c_str());
        has_image_ = false;
    } catch (const cv::Exception& e) {
        RCLCPP_ERROR(get_logger(), "OpenCV error: %s (encoding: %s)", e.what(), msg->encoding.c_str());
        has_image_ = false;
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Image processing error: %s", e.what());
        has_image_ = false;
    }
}

void AIDecisionNode::depth_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (!msg || msg->data.empty()) {
        RCLCPP_WARN(get_logger(), "Received empty depth message");
        return;
    }
    
    std::lock_guard<std::mutex> lock(image_mutex_);
    try {
        cv_bridge::CvImagePtr cv_ptr;
        
        // Auto-detect depth encoding format
        if (msg->encoding == sensor_msgs::image_encodings::TYPE_16UC1 ||
            msg->encoding == sensor_msgs::image_encodings::MONO16) {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::TYPE_16UC1);
        } else if (msg->encoding == sensor_msgs::image_encodings::TYPE_32FC1) {
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::TYPE_32FC1);
        } else {
            // Try to convert to 16UC1 as fallback
            cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::TYPE_16UC1);
        }
        
        // Validate the converted depth image
        if (cv_ptr && !cv_ptr->image.empty() && cv_ptr->image.cols > 0 && cv_ptr->image.rows > 0) {
            latest_depth_ = cv_ptr->image.clone();
            has_depth_ = true;
        } else {
            RCLCPP_WARN(get_logger(), "Converted depth image is invalid (encoding: %s)", msg->encoding.c_str());
            has_depth_ = false;
        }
    } catch (const cv_bridge::Exception& e) {
        RCLCPP_ERROR(get_logger(), "Depth CV Bridge error: %s (encoding: %s)", e.what(), msg->encoding.c_str());
        has_depth_ = false;
    } catch (const cv::Exception& e) {
        RCLCPP_ERROR(get_logger(), "Depth OpenCV error: %s (encoding: %s)", e.what(), msg->encoding.c_str());
        has_depth_ = false;
    } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Depth processing error: %s", e.what());
        has_depth_ = false;
    }
}

void AIDecisionNode::instruction_callback(const std_msgs::msg::String::SharedPtr msg) {
    RCLCPP_INFO(get_logger(), "Instruction: %s", msg->data.c_str());
    
    if (!check_first_instruction_health()) {
        RCLCPP_WARN(get_logger(), "System health check warning, some subsystems may be unavailable");
        RCLCPP_WARN(get_logger(), "Proceeding anyway (grasp/release use independent systems)");
    }
    
    std::lock_guard<std::mutex> lock(queue_mutex_);
    instruction_queue_.push(msg->data);
    queue_cv_.notify_one();
}

void AIDecisionNode::user_response_callback(const std_msgs::msg::String::SharedPtr msg) {
    RCLCPP_INFO(get_logger(), "User response: %s", msg->data.c_str());
    std::lock_guard<std::mutex> lock(user_response_mutex_);
    last_user_response_ = msg->data;
    waiting_for_user_response_ = false;
    user_response_cv_.notify_one();
}

void AIDecisionNode::cancel_callback(const std_msgs::msg::Empty::SharedPtr) {
    RCLCPP_INFO(get_logger(), "Cancel requested");
    is_cancelled_ = true;
    user_response_cv_.notify_all();
    nav_result_cv_.notify_all();
}

void AIDecisionNode::pause_callback(const std_msgs::msg::Empty::SharedPtr) {
    RCLCPP_INFO(get_logger(), "Pause requested");
    is_paused_ = true;
    publish_task_status("paused", "paused", "Task paused by user");
}

void AIDecisionNode::resume_callback(const std_msgs::msg::Empty::SharedPtr) {
    RCLCPP_INFO(get_logger(), "Resume requested");
    is_paused_ = false;
    pause_cv_.notify_all();
    publish_task_status("executing", "resumed", "Task resumed by user");
}

void AIDecisionNode::nav_result_callback(const ai_decision_msgs::msg::NavResult::SharedPtr msg) {
    RCLCPP_INFO(get_logger(), "Nav result: %s - %s", msg->status.c_str(), msg->message.c_str());
    
    last_nav_result_time_ = now();
    
    std::lock_guard<std::mutex> lock(nav_result_mutex_);
    last_nav_success_ = (msg->status == "completed" || msg->status == "success");
    last_nav_message_ = msg->message;
    waiting_for_nav_result_ = false;
    nav_result_cv_.notify_one();
}

void AIDecisionNode::map_callback(const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
    RCLCPP_INFO(get_logger(), "Received map: %dx%d, resolution=%.3f", 
               msg->info.width, msg->info.height, msg->info.resolution);
    
    if (!coverage_layer_->is_initialized()) {
        coverage_layer_->initialize_from_map(*msg);
        RCLCPP_INFO(get_logger(), "Coverage layer initialized from SLAM map");
        
        RCLCPP_INFO(get_logger(), "Calling publish_coverage_visualization...");
        publish_coverage_visualization();
        RCLCPP_INFO(get_logger(), "publish_coverage_visualization done");
    }
}

void AIDecisionNode::decision_worker() {
    while (running_) {
        std::string instruction;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this] { return !instruction_queue_.empty() || !running_; });
            if (!running_) break;
            instruction = instruction_queue_.front();
            instruction_queue_.pop();
        }
        
        is_cancelled_ = false;
        memory_->clear_masked();
        execute_interactive_loop(instruction);
    }
}

void AIDecisionNode::execute_interactive_loop(const std::string& instruction) {
    RCLCPP_INFO(get_logger(), "=== Starting Loop: %s ===", instruction.c_str());
    
    current_target_ = instruction;
    
    DecisionContext context;
    context.user_goal = instruction;
    
    bool task_completed = false;
    int iterations = 0;
    const int max_iterations = 20;
    
    while (running_ && !task_completed && iterations < max_iterations) {
        iterations++;
        
        if (is_cancelled_) {
            RCLCPP_INFO(get_logger(), "Task cancelled");
            break;
        }
        
        // 检查是否暂停
        if (is_paused_) {
            RCLCPP_INFO(get_logger(), "Task paused, waiting for resume...");
            std::unique_lock<std::mutex> lock(pause_mutex_);
            pause_cv_.wait(lock, [this] { return !is_paused_ || is_cancelled_ || !running_; });
            if (is_cancelled_) {
                RCLCPP_INFO(get_logger(), "Task cancelled while paused");
                break;
            }
        }
        
        RCLCPP_INFO(get_logger(), "--- Iteration %d ---", iterations);
        
        context.user_feedback = memory_->format_memory();
        context.user_feedback += "\nCoverage: " + std::to_string(static_cast<int>(coverage_layer_->get_coverage_percentage() * 100)) + "%";
        
        Action action;
        try {
            action = llm_service_->decide(context);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "LLM error: %s", e.what());
            break;
        }
        
        RCLCPP_INFO(get_logger(), "Thought: %s", action.thought.c_str());
        RCLCPP_INFO(get_logger(), "Action: %s", Action::action_type_to_string(action.type).c_str());
        
        publish_task_status("executing", Action::action_type_to_string(action.type), action.thought);
        
        if (action.type == ActionType::TaskComplete) {
            task_completed = true;
            RCLCPP_INFO(get_logger(), "Task completed!");
            publish_task_status("completed", "task_complete", action.thought);
        } else {
            ActionResult result = execute_action(action);
            context.add_history(action, result);
        }
    }
    
    if (!task_completed && iterations >= max_iterations) {
        RCLCPP_WARN(get_logger(), "Max iterations reached");
        publish_task_status("failed", "max_iterations", "Maximum iterations reached");
    }
}

ActionResult AIDecisionNode::execute_action(const Action& action) {
    switch (action.type) {
        case ActionType::Goto:
            return execute_goto(action);
        case ActionType::Search:
            return execute_search(action);
        case ActionType::Explore:
            return execute_explore(action);
        case ActionType::Dialog:
            return execute_dialog(action);
        case ActionType::Grasp:
            return execute_grasp(action);
        case ActionType::Release:
            return execute_release(action);
        default: {
            ActionResult res;
            res.success = false;
            res.message = "Unknown action";
            res.function_return = "Unknown action type";
            return res;
        }
    }
}

ActionResult AIDecisionNode::execute_goto(const Action& action) {
    ActionResult result;
    
    if (auto* p = std::get_if<GotoParams>(&action.params)) {
        if (p->target_type == GotoParams::TargetType::Object) {
            // 从语义地图获取物体世界坐标
            SemanticObject* obj = memory_->find_object(p->target_object);
            
            if (obj) {
                // 计算机器人应该面向物体的 yaw 角
                // 物体的 world_yaw 是物体相对于机器人的角度（在 map 坐标系中）
                // 机器人应该面向物体，所以 yaw = 物体的 world_yaw
                float target_yaw_deg = obj->world_yaw;
                float target_yaw_rad = target_yaw_deg * M_PI / 180.0f;
                
                RCLCPP_INFO(get_logger(), "Navigating to %s at world(%.2f, %.2f), yaw=%.1f deg", 
                           p->target_object.c_str(), obj->world_x, obj->world_y, target_yaw_deg);
                
                // 发布绝对坐标导航目标（包含 yaw）
                geometry_msgs::msg::PoseStamped nav_target;
                nav_target.header.frame_id = "map";
                nav_target.header.stamp = now();
                nav_target.pose.position.x = obj->world_x;
                nav_target.pose.position.y = obj->world_y;
                nav_target.pose.position.z = 0.0;
                
                // 设置 yaw 四元数
                nav_target.pose.orientation.x = 0.0;
                nav_target.pose.orientation.y = 0.0;
                nav_target.pose.orientation.z = std::sin(target_yaw_rad / 2.0);
                nav_target.pose.orientation.w = std::cos(target_yaw_rad / 2.0);
                
                nav_target_pub_->publish(nav_target);
                
                last_found_object_id_ = obj->id;
                
                // 等待导航结果
                RCLCPP_INFO(get_logger(), "Waiting for navigation to complete...");
                {
                    std::unique_lock<std::mutex> lock(nav_result_mutex_);
                    waiting_for_nav_result_ = true;
                    nav_result_cv_.wait(lock, [this] { 
                        return !waiting_for_nav_result_ || is_cancelled_ || !running_; 
                    });
                }
                
                if (is_cancelled_) {
                    result.success = false;
                    result.message = "Navigation cancelled";
                    result.function_return = "Navigation was cancelled.";
                } else if (last_nav_success_) {
                    result.success = true;
                    result.message = "Navigation completed";
                    result.function_return = "Arrived at " + p->target_object + " (world: " + 
                                            std::to_string(obj->world_x) + ", " + 
                                            std::to_string(obj->world_y) + ")";
                } else {
                    result.success = false;
                    result.message = "Navigation failed";
                    result.function_return = "Navigation failed: " + last_nav_message_;
                }
                
                RCLCPP_INFO(get_logger(), "Navigation result: %s", result.function_return.c_str());
            } else {
                result.success = false;
                result.message = p->target_object + " not found in semantic map";
                result.function_return = "No " + p->target_object + " found in semantic map.";
            }
        } else if (p->target_type == GotoParams::TargetType::RelativeCoord) {
            // 相对坐标导航（用于360度扫描旋转等）
            publish_nav_goal(p->relative_distance, p->relative_angle);
            
            RCLCPP_INFO(get_logger(), "Waiting for navigation to complete...");
            {
                std::unique_lock<std::mutex> lock(nav_result_mutex_);
                waiting_for_nav_result_ = true;
                nav_result_cv_.wait(lock, [this] { 
                    return !waiting_for_nav_result_ || is_cancelled_ || !running_; 
                });
            }
            
            if (is_cancelled_) {
                result.success = false;
                result.message = "Navigation cancelled";
                result.function_return = "Navigation was cancelled.";
            } else if (last_nav_success_) {
                result.success = true;
                result.message = "Navigation completed";
                result.function_return = "Arrived at relative position (" + 
                                         std::to_string(p->relative_distance) + "m, " +
                                         std::to_string(p->relative_angle) + "deg)";
            } else {
                result.success = false;
                result.message = "Navigation failed";
                result.function_return = "Navigation failed: " + last_nav_message_;
            }
        } else if (p->target_type == GotoParams::TargetType::AbsoluteCoord) {
            geometry_msgs::msg::PoseStamped nav_target;
            nav_target.header.frame_id = "map";
            nav_target.header.stamp = now();
            nav_target.pose.position.x = p->absolute_x;
            nav_target.pose.position.y = p->absolute_y;
            nav_target.pose.position.z = 0.0;
            nav_target.pose.orientation.w = 1.0;
            
            RCLCPP_INFO(get_logger(), "Navigating to absolute coords (%.2f, %.2f)", 
                       p->absolute_x, p->absolute_y);
            
            nav_target_pub_->publish(nav_target);
            
            RCLCPP_INFO(get_logger(), "Waiting for navigation to complete...");
            {
                std::unique_lock<std::mutex> lock(nav_result_mutex_);
                waiting_for_nav_result_ = true;
                nav_result_cv_.wait(lock, [this] { 
                    return !waiting_for_nav_result_ || is_cancelled_ || !running_; 
                });
            }
            
            if (is_cancelled_) {
                result.success = false;
                result.message = "Navigation cancelled";
                result.function_return = "Navigation was cancelled.";
            } else if (last_nav_success_) {
                result.success = true;
                result.message = "Navigation completed";
                result.function_return = "Arrived at absolute coords (" + 
                                         std::to_string(p->absolute_x) + ", " +
                                         std::to_string(p->absolute_y) + ")";
            } else {
                result.success = false;
                result.message = "Navigation failed";
                result.function_return = "Navigation failed: " + last_nav_message_;
            }
        }
    }
    
    return result;
}

ActionResult AIDecisionNode::execute_search(const Action& action) {
    ActionResult result;
    
    if (auto* p = std::get_if<SearchParams>(&action.params)) {
        RCLCPP_INFO(get_logger(), "Searching for: %s (scan_360: %s)", 
                   p->target_object.c_str(), p->scan_360 ? "true" : "false");
        
        std::vector<DetectedObject> all_detected;
        
        update_robot_pose();
        float current_robot_x, current_robot_y, current_robot_yaw;
        {
            std::lock_guard<std::mutex> lock(pose_mutex_);
            current_robot_x = robot_x_;
            current_robot_y = robot_y_;
            current_robot_yaw = robot_yaw_;
        }
        
        if (p->scan_360) {
            RCLCPP_INFO(get_logger(), "Starting 360-degree scan...");
            
            // OPTIMIZATION: Reduce scan steps from 8 to 4 for faster scanning
            const int scan_steps = 4;  // Was 8
            const float angle_step = 90.0f;  // Was 45.0f
            
            for (int step = 0; step < scan_steps; ++step) {
                if (step > 0) {
                    geometry_msgs::msg::Point turn_msg;
                    turn_msg.x = 0.0;
                    turn_msg.y = 0.0;
                    turn_msg.z = angle_step;
                    relative_goal_pub_->publish(turn_msg);
                    
                    RCLCPP_INFO(get_logger(), "360 scan step %d/%d: turning %.0f degrees", 
                               step, scan_steps, angle_step);
                    
                    {
                        std::unique_lock<std::mutex> lock(nav_result_mutex_);
                        waiting_for_nav_result_ = true;
                        nav_result_cv_.wait(lock, [this] { 
                            return !waiting_for_nav_result_ || is_cancelled_ || !running_; 
                        });
                        
                        if (!last_nav_success_) {
                            RCLCPP_WARN(get_logger(), "Rotation failed: %s", last_nav_message_.c_str());
                        }
                    }
                    
                    if (is_cancelled_) {
                        result.success = false;
                        result.message = "Scan cancelled";
                        result.function_return = "360-degree scan was cancelled.";
                        return result;
                    }
                    
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                }
                
                bool tf_ok = false;
                float scan_robot_x = 0, scan_robot_y = 0, scan_robot_yaw = 0;
                
                for (int retry = 0; retry < 5; ++retry) {
                    if (update_robot_pose()) {
                        std::lock_guard<std::mutex> lock(pose_mutex_);
                        scan_robot_x = robot_x_;
                        scan_robot_y = robot_y_;
                        scan_robot_yaw = robot_yaw_;
                        tf_ok = true;
                        break;
                    }
                    
                    RCLCPP_WARN(get_logger(), "TF not ready, retry %d/5", retry + 1);
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                }
                
                if (!tf_ok) {
                    RCLCPP_ERROR(get_logger(), "Failed to get TF for scan step %d", step);
                    continue;
                }
                
                RCLCPP_INFO(get_logger(), "Scan step %d: robot at (%.2f, %.2f), yaw=%.1f deg", 
                           step, scan_robot_x, scan_robot_y, scan_robot_yaw);
                
                cv::Mat image, depth;
                {
                    std::lock_guard<std::mutex> lock(image_mutex_);
                    if (!has_image_) {
                        RCLCPP_WARN(get_logger(), "No image at step %d", step);
                        continue;
                    }
                    image = latest_image_.clone();
                    if (has_depth_) {
                        depth = latest_depth_.clone();
                    }
                }
                
                std::string prompt = p->target_object.empty() ? 
                    "table . chair . door . desk" : 
                    p->target_object;
                
                // OPTIMIZATION: Use async vision processing
                auto start_time = std::chrono::steady_clock::now();
                
                ScanResult scan;
                try {
                    // Launch async vision task
                    auto vision_task = std::async(std::launch::async, [this, image, prompt, depth]() {
                        return vision_processor_->scan(image, prompt, depth);
                    });
                    
                    // Wait with timeout (max 30 seconds per scan)
                    if (vision_task.wait_for(std::chrono::seconds(30)) == std::future_status::ready) {
                        scan = vision_task.get();
                        vision_fail_count_ = 0;
                        vision_healthy_ = true;
                    } else {
                        RCLCPP_WARN(get_logger(), "Vision timeout after 30s at step %d", step);
                        vision_fail_count_++;
                        continue;
                    }
                    
                    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start_time).count();
                    RCLCPP_DEBUG(get_logger(), "Vision processing took %ld ms", elapsed);
                    
                } catch (const std::exception& e) {
                    vision_fail_count_++;
                    RCLCPP_ERROR(get_logger(), "Vision failed (%d/%d): %s", 
                                vision_fail_count_.load(), MAX_VISION_FAILS, e.what());
                    if (vision_fail_count_ >= MAX_VISION_FAILS) {
                        vision_healthy_ = false;
                        RCLCPP_ERROR(get_logger(), "Vision service marked as UNHEALTHY");
                    }
                    continue;
                }
                
                for (const auto& obj : scan.objects) {
                    if (obj.confidence < 0.5f) {
                        RCLCPP_DEBUG(get_logger(), "Filtered low confidence: %s (%.3f)", 
                                    obj.type.c_str(), obj.confidence);
                        continue;
                    }
                    
                    memory_->add_object(obj, scan_robot_x, scan_robot_y, scan_robot_yaw);
                }
                
                if (coverage_layer_->is_initialized()) {
                    coverage_layer_->update_from_scan(scan_robot_x, scan_robot_y, scan_robot_yaw);
                }
            }
            
            RCLCPP_INFO(get_logger(), "360 scan completed. Semantic map: %s", 
                       memory_->format_memory().c_str());
            
            publish_coverage_visualization();
            
        } else {
            cv::Mat image, depth;
            {
                std::lock_guard<std::mutex> lock(image_mutex_);
                if (!has_image_) {
                    ActionResult res;
                    res.success = false;
                    res.message = "No image";
                    res.function_return = "No camera image available";
                    return res;
                }
                image = latest_image_.clone();
                if (has_depth_) {
                    depth = latest_depth_.clone();
                }
            }
            
            std::string prompt = p->target_object.empty() ? 
                "table . chair . door . desk" : 
                p->target_object;
            
            ScanResult scan;
            try {
                scan = vision_processor_->scan(image, prompt, depth);
                vision_fail_count_ = 0;
                vision_healthy_ = true;
            } catch (const std::exception& e) {
                vision_fail_count_++;
                RCLCPP_ERROR(get_logger(), "Vision failed (%d/%d): %s", 
                            vision_fail_count_.load(), MAX_VISION_FAILS, e.what());
                if (vision_fail_count_ >= MAX_VISION_FAILS) {
                    vision_healthy_ = false;
                    RCLCPP_ERROR(get_logger(), "Vision service marked as UNHEALTHY");
                }
            }
            
            for (const auto& obj : scan.objects) {
                if (obj.confidence < 0.5f) {
                    RCLCPP_WARN(get_logger(), "Filtered low confidence detection: %s (%.3f)", 
                               obj.type.c_str(), obj.confidence);
                    continue;
                }
                
                memory_->add_object(obj, current_robot_x, current_robot_y, current_robot_yaw);
            }
            
            if (coverage_layer_->is_initialized()) {
                coverage_layer_->update_from_scan(current_robot_x, current_robot_y, current_robot_yaw);
            }
        }
        
        SemanticObject* found = memory_->find_object(p->target_object);
        if (found) {
            result.success = true;
            result.function_return = "Found " + found->type + " at world(" + 
                                 std::to_string(found->world_x) + ", " + 
                                 std::to_string(found->world_y) + ") confidence=" + 
                                 std::to_string(found->confidence);
            last_found_object_id_ = found->id;
        } else {
            result.success = false;
            result.function_return = "No " + p->target_object + " found with confidence >= 0.5.";
        }
    }
    
    return result;
}

ActionResult AIDecisionNode::execute_explore(const Action& action) {
    ActionResult result;
    
    if (auto* p = std::get_if<ExploreParams>(&action.params)) {
        RCLCPP_INFO(get_logger(), "Exploring for: %s (selected_frontier: %d)", 
                   p->target_object.c_str(), p->selected_frontier_id);
        
        if (!vision_healthy_) {
            result.success = false;
            result.message = "Vision service unhealthy";
            result.function_return = "视觉服务不可用，无法执行探索。请检查 GroundingSAM 服务。";
            return result;
        }
        
        if (!coverage_layer_->is_initialized()) {
            result.success = false;
            result.message = "Coverage layer not initialized";
            result.function_return = "SLAM map not available. Cannot explore.";
            return result;
        }
        
        float coverage = coverage_layer_->get_coverage_percentage();
        RCLCPP_INFO(get_logger(), "Current coverage: %.1f%%", coverage * 100.0f);
        
        if (coverage >= COVERAGE_THRESHOLD) {
            result.success = false;
            result.message = "Area fully explored";
            result.function_return = "该区域已完全检索（覆盖率 " + 
                                     std::to_string(static_cast<int>(coverage * 100)) + 
                                     "%），目标不存在。请指示下一个房间或放弃任务。";
            return result;
        }
        
        const auto& semantic_objects = memory_->get_all_objects();
        current_frontiers_ = coverage_layer_->detect_frontiers(semantic_objects);
        
        if (current_frontiers_.empty()) {
            result.success = false;
            result.message = "No frontiers found";
            result.function_return = "没有发现可探索的未知区域。";
            return result;
        }
        
        publish_coverage_visualization();
        
        std::ostringstream frontier_info;
        frontier_info << "发现 " << current_frontiers_.size() << " 个待探索区域:\n";
        for (size_t i = 0; i < current_frontiers_.size(); ++i) {
            const auto& f = current_frontiers_[i];
            frontier_info << "  [" << i << "] " << f.description 
                         << " (位置: " << std::fixed << std::setprecision(1) 
                         << f.center_x << ", " << f.center_y << ")\n";
        }
        
        RCLCPP_INFO(get_logger(), "%s", frontier_info.str().c_str());
        
        int target_id = p->selected_frontier_id;
        if (target_id >= 0 && target_id < static_cast<int>(current_frontiers_.size())) {
            const VisualFrontier& target = current_frontiers_[target_id];
            
            RCLCPP_INFO(get_logger(), "Navigating to frontier %d: %s at (%.2f, %.2f)", 
                       target_id, target.description.c_str(), 
                       target.center_x, target.center_y);
            
            geometry_msgs::msg::PoseStamped nav_target;
            nav_target.header.frame_id = "map";
            nav_target.header.stamp = now();
            nav_target.pose.position.x = target.center_x;
            nav_target.pose.position.y = target.center_y;
            nav_target.pose.position.z = 0.0;
            nav_target.pose.orientation.w = 1.0;
            
            nav_target_pub_->publish(nav_target);
            
            RCLCPP_INFO(get_logger(), "Waiting for exploration navigation to complete...");
            {
                std::unique_lock<std::mutex> lock(nav_result_mutex_);
                waiting_for_nav_result_ = true;
                nav_result_cv_.wait(lock, [this] { 
                    return !waiting_for_nav_result_ || is_cancelled_ || !running_; 
                });
            }
            
            if (is_cancelled_) {
                result.success = false;
                result.message = "Exploration cancelled";
                result.function_return = "探索被取消。";
            } else if (last_nav_success_) {
                RCLCPP_INFO(get_logger(), "Arrived at frontier, starting 360 scan...");
                
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                
                const int scan_steps = 8;
                const float angle_step = 45.0f;
                
                for (int step = 0; step < scan_steps; ++step) {
                    if (step > 0) {
                        geometry_msgs::msg::Point turn_msg;
                        turn_msg.x = 0.0;
                        turn_msg.y = 0.0;
                        turn_msg.z = angle_step;
                        relative_goal_pub_->publish(turn_msg);
                        
                        RCLCPP_INFO(get_logger(), "Explore scan step %d/%d: turning %.0f degrees", 
                                   step, scan_steps, angle_step);
                        
                        {
                            std::unique_lock<std::mutex> lock(nav_result_mutex_);
                            waiting_for_nav_result_ = true;
                            nav_result_cv_.wait(lock, [this] { 
                                return !waiting_for_nav_result_ || is_cancelled_ || !running_; 
                            });
                            
                            if (!last_nav_success_) {
                                RCLCPP_WARN(get_logger(), "Rotation failed: %s", last_nav_message_.c_str());
                            }
                        }
                        
                        if (is_cancelled_) {
                            result.success = false;
                            result.message = "Explore scan cancelled";
                            result.function_return = "探索扫描被取消。";
                            return result;
                        }
                        
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    }
                    
                    float scan_robot_x = 0, scan_robot_y = 0, scan_robot_yaw = 0;
                    for (int retry = 0; retry < 5; ++retry) {
                        if (update_robot_pose()) {
                            std::lock_guard<std::mutex> lock(pose_mutex_);
                            scan_robot_x = robot_x_;
                            scan_robot_y = robot_y_;
                            scan_robot_yaw = robot_yaw_;
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    }
                    
                    cv::Mat image, depth;
                    {
                        std::lock_guard<std::mutex> lock(image_mutex_);
                        if (!has_image_) {
                            RCLCPP_WARN(get_logger(), "No image at explore scan step %d", step);
                            continue;
                        }
                        image = latest_image_.clone();
                        if (has_depth_) {
                            depth = latest_depth_.clone();
                        }
                    }
                    
                    std::string prompt = p->target_object.empty() ? 
                        "table . chair . door . desk" : 
                        p->target_object;
                    
                    ScanResult scan;
                    try {
                        scan = vision_processor_->scan(image, prompt, depth);
                        vision_fail_count_ = 0;
                        vision_healthy_ = true;
                    } catch (const std::exception& e) {
                        vision_fail_count_++;
                        RCLCPP_ERROR(get_logger(), "Vision failed (%d/%d): %s", 
                                    vision_fail_count_.load(), MAX_VISION_FAILS, e.what());
                        if (vision_fail_count_ >= MAX_VISION_FAILS) {
                            vision_healthy_ = false;
                            RCLCPP_ERROR(get_logger(), "Vision service marked as UNHEALTHY - aborting exploration");
                            result.success = false;
                            result.message = "Vision service unavailable";
                            result.function_return = "视觉服务不可用，探索中止。";
                            return result;
                        }
                    }
                    
                    for (const auto& obj : scan.objects) {
                        if (obj.confidence < 0.5f) {
                            continue;
                        }
                        memory_->add_object(obj, scan_robot_x, scan_robot_y, scan_robot_yaw);
                    }
                    
                    coverage_layer_->update_from_scan(scan_robot_x, scan_robot_y, scan_robot_yaw);
                }
                
                publish_coverage_visualization();
                
                float new_coverage = coverage_layer_->get_coverage_percentage();
                std::string semantic_map = memory_->format_memory();
                
                SemanticObject* found = memory_->find_object(p->target_object);
                if (found) {
                    result.success = true;
                    result.message = "Target found during exploration";
                    result.function_return = "探索完成。\n覆盖率: " + std::to_string(static_cast<int>(new_coverage * 100)) + "%\n" + semantic_map;
                } else {
                    result.success = true;
                    result.message = "Exploration completed, target not found";
                    result.function_return = "探索完成。\n覆盖率: " + std::to_string(static_cast<int>(new_coverage * 100)) + "%\n" + semantic_map;
                }
                
            } else {
                result.success = false;
                result.message = "Exploration navigation failed";
                result.function_return = "探索导航失败: " + last_nav_message_;
            }
            
        } else {
            result.success = true;
            result.message = "Frontiers detected";
            result.function_return = frontier_info.str();
        }
    }
    
    return result;
}

ActionResult AIDecisionNode::execute_dialog(const Action& action) {
    ActionResult result;
    
    if (auto* p = std::get_if<DialogParams>(&action.params)) {
        RCLCPP_INFO(get_logger(), "Dialog: %s", p->content.c_str());
        
        // 发布问题到 UI
        std_msgs::msg::String ask_msg;
        ask_msg.data = p->content;
        ask_user_pub_->publish(ask_msg);
        
        // 等待用户响应
        {
            std::unique_lock<std::mutex> lock(user_response_mutex_);
            waiting_for_user_response_ = true;
            user_response_cv_.wait(lock, [this] { 
                return !waiting_for_user_response_ || is_cancelled_ || !running_; 
            });
        }
        
        if (is_cancelled_) {
            ActionResult res;
            res.success = false;
            res.message = "Cancelled";
            res.function_return = "Dialog cancelled";
            return res;
        }
        
        result.success = true;
        result.message = "User responded";
        result.function_return = "User said: " + last_user_response_;
        
        // C++ 端自动处理用户确认
        if (last_user_response_.find("是") != std::string::npos ||
            last_user_response_.find("对") != std::string::npos ||
            last_user_response_.find("yes") != std::string::npos ||
            last_user_response_.find("Yes") != std::string::npos) {
            
            if (!last_found_object_id_.empty()) {
                memory_->verify_object(last_found_object_id_);
            }
        } else if (last_user_response_.find("不") != std::string::npos ||
                   last_user_response_.find("no") != std::string::npos ||
                   last_user_response_.find("No") != std::string::npos) {
            
            // 用户否认，屏蔽该物体
            if (!last_found_object_id_.empty()) {
                memory_->mask_object(last_found_object_id_);
                result.function_return += " (Object masked, will search for another)";
            }
        }
    }
    
    return result;
}

ActionResult AIDecisionNode::execute_grasp(const Action& action) {
    ActionResult result;
    
    if (auto* p = std::get_if<GraspParams>(&action.params)) {
        RCLCPP_INFO(get_logger(), "Grasp: target=%s", 
                   p->target_object.c_str());
        
        publish_task_status("running", "grasp", "Executing grasp for " + p->target_object);
        
        // 调用 Python 抓取脚本
        std::string script_path = "/home/fjj/car_ws/mycobot_grasp_system/grasp_action_server.py";
        std::string cmd = "python3 " + script_path + " --target \"" + p->target_object + "\"";
        
        RCLCPP_INFO(get_logger(), "Executing grasp command: %s", cmd.c_str());
        
        // 执行命令并获取结果
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) {
            result.success = false;
            result.message = "Failed to execute grasp script";
            result.function_return = "Error: Could not start grasp_action_server.py";
            return result;
        }
        
        char buffer[4096];
        std::string output;
        while (fgets(buffer, sizeof(buffer), pipe)) {
            output += buffer;
        }
        
        int exit_code = pclose(pipe);
        
        RCLCPP_INFO(get_logger(), "Grasp script output: %s", output.c_str());
        RCLCPP_INFO(get_logger(), "Grasp script exit code: %d", exit_code);
        
        // 解析输出结果
        if (output.find("SUCCESS") != std::string::npos) {
            result.success = true;
            result.message = "Grasp successful";
            result.function_return = output;
            
            // 更新语义地图，标记物体已被抓取
            if (!last_found_object_id_.empty()) {
                memory_->mask_object(last_found_object_id_);
            }
        } else if (output.find("FAIL") != std::string::npos || output.find("ERROR") != std::string::npos) {
            result.success = false;
            result.message = "Grasp failed";
            result.function_return = output;
        } else if (exit_code != 0) {
            result.success = false;
            result.message = "Grasp script exited with error";
            result.function_return = "Exit code: " + std::to_string(exit_code) + "\n" + output;
        } else {
            result.success = false;
            result.message = "Grasp result unknown";
            result.function_return = output;
        }
    }
    
    return result;
}

ActionResult AIDecisionNode::execute_release(const Action& action) {
    ActionResult result;
    
    if (auto* p = std::get_if<ReleaseParams>(&action.params)) {
        RCLCPP_INFO(get_logger(), "Release: location=%s", p->target_location.c_str());
        
        publish_task_status("running", "release", "Executing release");
        
        // 调用 Python 释放脚本
        std::string script_path = "/home/fjj/car_ws/mycobot_grasp_system/grasp_action_server.py";
        std::string cmd = "python3 " + script_path + " --release";
        
        if (!p->target_location.empty()) {
            cmd += " --location \"" + p->target_location + "\"";
        }
        
        RCLCPP_INFO(get_logger(), "Executing release command: %s", cmd.c_str());
        
        // 执行命令并获取结果
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) {
            result.success = false;
            result.message = "Failed to execute release script";
            result.function_return = "Error: Could not start grasp_action_server.py";
            return result;
        }
        
        char buffer[4096];
        std::string output;
        while (fgets(buffer, sizeof(buffer), pipe)) {
            output += buffer;
        }
        
        int exit_code = pclose(pipe);
        
        RCLCPP_INFO(get_logger(), "Release script output: %s", output.c_str());
        RCLCPP_INFO(get_logger(), "Release script exit code: %d", exit_code);
        
        // 解析输出结果
        if (output.find("SUCCESS") != std::string::npos) {
            result.success = true;
            result.message = "Release successful";
            result.function_return = output;
        } else if (output.find("FAIL") != std::string::npos || output.find("ERROR") != std::string::npos) {
            result.success = false;
            result.message = "Release failed";
            result.function_return = output;
        } else if (exit_code != 0) {
            result.success = false;
            result.message = "Release script exited with error";
            result.function_return = "Exit code: " + std::to_string(exit_code) + "\n" + output;
        } else {
            result.success = false;
            result.message = "Release result unknown";
            result.function_return = output;
        }
    }
    
    return result;
}

void AIDecisionNode::publish_nav_goal(float distance, float angle) {
    geometry_msgs::msg::Point msg;
    msg.x = distance;
    msg.y = 0.0;
    msg.z = angle;
    relative_goal_pub_->publish(msg);
    RCLCPP_INFO(get_logger(), "Nav goal: %.2fm, %.1fdeg", distance, angle);
}

void AIDecisionNode::publish_task_status(const std::string& status, 
                                          const std::string& action,
                                          const std::string& thought) {
    update_robot_pose();
    
    ai_decision_msgs::msg::TaskStatus msg;
    msg.task_id = "task_" + std::to_string(std::time(nullptr));
    msg.goal = current_target_.empty() ? "寻找桌子" : current_target_;
    msg.status = status;
    msg.current_action = action;
    msg.error_message = thought;
    msg.progress_percentage = 0.0;
    msg.semantic_map_objects = static_cast<int>(memory_->format_memory().length() > 20 ? 1 : 0);
    
    {
        std::lock_guard<std::mutex> lock(pose_mutex_);
        msg.robot_pose_x = robot_x_;
        msg.robot_pose_y = robot_y_;
        msg.robot_pose_z = robot_yaw_;
    }
    
    task_status_pub_->publish(msg);
}

bool AIDecisionNode::update_robot_pose() {
    try {
        auto transform = tf_buffer_->lookupTransform(
            "map", "base_link",
            tf2::TimePointZero);
        
        std::lock_guard<std::mutex> lock(pose_mutex_);
        robot_x_ = transform.transform.translation.x;
        robot_y_ = transform.transform.translation.y;
        
        tf2::Quaternion q(
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w);
        tf2::Matrix3x3 m(q);
        double roll, pitch, yaw_rad;
        m.getRPY(roll, pitch, yaw_rad);
        
        robot_yaw_ = yaw_rad * 180.0 / M_PI;
        
        RCLCPP_DEBUG(get_logger(), "Robot pose updated: (%.2f, %.2f), yaw=%.1f deg", 
                    robot_x_, robot_y_, robot_yaw_);
        return true;
    } catch (const tf2::TransformException& ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
            "TF not available: %s", ex.what());
        return false;
    }
}

void AIDecisionNode::publish_coverage_visualization() {
    if (!coverage_layer_->is_initialized()) {
        return;
    }
    
    auto coverage_msg = coverage_layer_->get_coverage_grid_msg();
    coverage_msg.header.stamp = now();
    coverage_grid_pub_->publish(coverage_msg);
    
    auto occupancy_msg = coverage_layer_->get_occupancy_grid_msg();
    occupancy_msg.header.stamp = now();
    coverage_map_pub_->publish(occupancy_msg);
    
    auto markers = create_frontier_markers(current_frontiers_);
    frontier_markers_pub_->publish(markers);
    
    publish_semantic_map();
    
    RCLCPP_INFO(get_logger(), "Published coverage visualization: %.1f%% covered", 
                coverage_msg.coverage_percentage * 100.0f);
}

void AIDecisionNode::publish_semantic_map() {
    update_robot_pose();
    
    ai_decision_msgs::msg::SemanticMap semantic_map_msg;
    
    {
        std::lock_guard<std::mutex> lock(pose_mutex_);
        semantic_map_msg.robot_pose_x = robot_x_;
        semantic_map_msg.robot_pose_y = robot_y_;
        semantic_map_msg.robot_pose_z = robot_yaw_;
    }
    
    std::time_t now_time = std::time(nullptr);
    std::stringstream ss;
    ss << now_time;
    semantic_map_msg.timestamp = ss.str();
    
    const auto& objects = memory_->get_all_objects();
    semantic_map_msg.total_objects = static_cast<int>(objects.size());
    
    for (const auto& [id, obj] : objects) {
        ai_decision_msgs::msg::SemanticObject obj_msg;
        obj_msg.id = obj.id;
        obj_msg.type = obj.type;
        obj_msg.position_x = obj.world_x;
        obj_msg.position_y = obj.world_y;
        obj_msg.position_z = 0.0f;
        obj_msg.confidence = obj.confidence;
        obj_msg.last_seen = ss.str();
        obj_msg.description = obj.type + " (conf:" + std::to_string(obj.confidence) + ")";
        semantic_map_msg.objects.push_back(obj_msg);
    }
    
    semantic_map_pub_->publish(semantic_map_msg);
}

visualization_msgs::msg::MarkerArray AIDecisionNode::create_frontier_markers(const std::vector<VisualFrontier>& frontiers) {
    visualization_msgs::msg::MarkerArray marker_array;
    
    for (size_t i = 0; i < frontiers.size(); ++i) {
        const auto& frontier = frontiers[i];
        
        visualization_msgs::msg::Marker sphere_marker;
        sphere_marker.header.frame_id = "map";
        sphere_marker.header.stamp = now();
        sphere_marker.ns = "frontier_centers";
        sphere_marker.id = static_cast<int>(i);
        sphere_marker.type = visualization_msgs::msg::Marker::SPHERE;
        sphere_marker.action = visualization_msgs::msg::Marker::ADD;
        
        sphere_marker.pose.position.x = frontier.center_x;
        sphere_marker.pose.position.y = frontier.center_y;
        sphere_marker.pose.position.z = 0.3;
        sphere_marker.pose.orientation.w = 1.0;
        
        sphere_marker.scale.x = 0.3;
        sphere_marker.scale.y = 0.3;
        sphere_marker.scale.z = 0.3;
        
        sphere_marker.color.r = 1.0f;
        sphere_marker.color.g = 0.5f;
        sphere_marker.color.b = 0.0f;
        sphere_marker.color.a = 0.8f;
        
        sphere_marker.lifetime = rclcpp::Duration::from_seconds(0);
        
        marker_array.markers.push_back(sphere_marker);
        
        visualization_msgs::msg::Marker text_marker;
        text_marker.header.frame_id = "map";
        text_marker.header.stamp = now();
        text_marker.ns = "frontier_labels";
        text_marker.id = static_cast<int>(i) + 1000;
        text_marker.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        text_marker.action = visualization_msgs::msg::Marker::ADD;
        
        text_marker.pose.position.x = frontier.center_x;
        text_marker.pose.position.y = frontier.center_y;
        text_marker.pose.position.z = 0.6;
        text_marker.pose.orientation.w = 1.0;
        
        text_marker.scale.z = 0.2;
        
        text_marker.color.r = 1.0f;
        text_marker.color.g = 1.0f;
        text_marker.color.b = 1.0f;
        text_marker.color.a = 1.0f;
        
        text_marker.text = "[" + std::to_string(i) + "] " + frontier.description;
        text_marker.lifetime = rclcpp::Duration::from_seconds(0);
        
        marker_array.markers.push_back(text_marker);
    }
    
    if (frontiers.empty()) {
        visualization_msgs::msg::Marker delete_marker;
        delete_marker.header.frame_id = "map";
        delete_marker.header.stamp = now();
        delete_marker.ns = "frontier_centers";
        delete_marker.id = 0;
        delete_marker.action = visualization_msgs::msg::Marker::DELETEALL;
        marker_array.markers.push_back(delete_marker);
        
        visualization_msgs::msg::Marker delete_text;
        delete_text.header.frame_id = "map";
        delete_text.header.stamp = now();
        delete_text.ns = "frontier_labels";
        delete_text.id = 0;
        delete_text.action = visualization_msgs::msg::Marker::DELETEALL;
        marker_array.markers.push_back(delete_text);
    }
    
    return marker_array;
}

bool AIDecisionNode::check_system_health() {
    rclcpp::Time current_time = now();
    
    bool camera_ok = has_image_ && 
        (last_image_time_.nanoseconds() > 0) && 
        (current_time.seconds() - last_image_time_.seconds() < HEALTH_TIMEOUT_SEC);
    
    bool nav_ok = (last_nav_result_time_.nanoseconds() == 0) || 
                  (current_time.seconds() - last_nav_result_time_.seconds() < 30.0);
    
    bool vision_ok = vision_healthy_;
    bool tf_ok = update_robot_pose();
    
    system_healthy_ = camera_ok && vision_ok && tf_ok;
    
    if (!system_healthy_) {
        RCLCPP_WARN(get_logger(), "System health check: camera=%s, vision=%s, tf=%s, nav=%s",
                   camera_ok ? "OK" : "FAIL",
                   vision_ok ? "OK" : "FAIL",
                   tf_ok ? "OK" : "FAIL",
                   nav_ok ? "OK" : "FAIL");
    }
    
    return system_healthy_;
}

bool AIDecisionNode::check_first_instruction_health() {
    if (first_instruction_checked_) {
        return check_system_health();
    }
    
    RCLCPP_INFO(get_logger(), "=== First instruction health check ===");
    
    bool camera_ok = has_image_;
    RCLCPP_INFO(get_logger(), "Camera: %s (SKIPPED - no camera required for manual control)", camera_ok ? "OK" : "FAIL");
    
    bool tf_ok = update_robot_pose();
    RCLCPP_INFO(get_logger(), "TF (robot pose): %s", tf_ok ? "OK" : "FAIL");
    
    RCLCPP_INFO(get_logger(), "Testing vision service (HTTP connection)...");
    bool vision_ok = false;
    try {
        CURL* curl = curl_easy_init();
        if (curl) {
            struct curl_slist* headers = nullptr;
            headers = curl_slist_append(headers, "Content-Type: application/json");
            
            curl_easy_setopt(curl, CURLOPT_URL, "http://localhost:8001/detect");
            curl_easy_setopt(curl, CURLOPT_POST, 1L);
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, "{}");
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
            curl_easy_setopt(curl, CURLOPT_TIMEOUT, 5L);
            CURLcode res = curl_easy_perform(curl);
            curl_slist_free_all(headers);
            curl_easy_cleanup(curl);
            
            if (res == CURLE_OK) {
                vision_ok = true;
                vision_healthy_ = true;
                RCLCPP_INFO(get_logger(), "Vision service: OK");
            } else {
                vision_healthy_ = false;
                RCLCPP_WARN(get_logger(), "Vision service: FAIL (%s) - SKIPPED", curl_easy_strerror(res));
                vision_ok = true;
            }
        } else {
            RCLCPP_WARN(get_logger(), "Vision service: FAIL (CURL init failed) - SKIPPED");
            vision_ok = true;
        }
    } catch (const std::exception& e) {
        vision_healthy_ = false;
        RCLCPP_WARN(get_logger(), "Vision service: FAIL (%s) - SKIPPED", e.what());
        vision_ok = true;
    }
    
    auto nav_subscribers = count_subscribers("/relative_goal");
    bool nav_ok = nav_subscribers > 0;
    RCLCPP_INFO(get_logger(), "Navigation (relative_goal subscribers): %s (%lu)", 
               nav_ok ? "OK" : "FAIL", nav_subscribers);
    
    bool all_ok = tf_ok && nav_ok;
    
    if (all_ok) {
        RCLCPP_INFO(get_logger(), "=== Systems ready for manual control ===");
    } else {
        RCLCPP_WARN(get_logger(), "=== System health check: some subsystems unhealthy ===");
        RCLCPP_WARN(get_logger(), "Unhealthy: %s%s",
                    !tf_ok ? "tf " : "",
                    !nav_ok ? "navigation " : "");
    }
    
    first_instruction_checked_ = true;
    return all_ok;
}

bool AIDecisionNode::check_vision_health() {
    return vision_healthy_;
}

void AIDecisionNode::report_system_status() {
    RCLCPP_INFO(get_logger(), "System Status: camera=%s, vision=%s (fails=%d), tf=%s",
               has_image_ ? "OK" : "NO_IMAGE",
               vision_healthy_ ? "OK" : "FAIL",
               vision_fail_count_.load(),
               update_robot_pose() ? "OK" : "FAIL");
}

} // namespace ai_decision_ros

#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(ai_decision_ros::AIDecisionNode)
