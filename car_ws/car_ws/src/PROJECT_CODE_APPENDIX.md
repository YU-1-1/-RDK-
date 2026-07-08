# AI智能移动机器人导航系统 - 核心代码附录

---

## 一、AI决策核心模块

### 1.1 动作类型定义 (types.hpp)

```cpp
namespace ai_decision {

enum class ActionType {
    Goto,       // 导航到某点或某物
    Search,     // 观察当前区域
    Explore,    // 探索未知区域
    Dialog,     // 与用户对话
    Grasp,      // 夹取物体
    Release,    // 放下物体
    TaskComplete,
    Unknown
};

struct GotoParams {
    enum class TargetType { Object, RelativeCoord, AbsoluteCoord };
    TargetType target_type;
    std::string target_object;
    float relative_distance, relative_angle;
    float absolute_x, absolute_y;
};

struct SearchParams {
    std::string target_object;
    bool scan_360{false};
};

struct ExploreParams {
    std::string target_object;
    int selected_frontier_id{-1};
};

struct DialogParams {
    std::string content;
    bool is_confirmation{false};
};

struct GraspParams {
    std::string target_object;
};

struct ReleaseParams {
    std::string target_location;
};

struct Action {
    ActionType type;
    ActionParams params;
    std::string thought;
};

struct DetectedObject {
    std::string id, type;
    float confidence, distance, angle;
    float world_x, world_y;
    bool verified{false}, masked{false};
};

struct ScanResult {
    std::string scan_id;
    std::vector<DetectedObject> objects;
};

struct ActionResult {
    bool success{false};
    std::string message;
    std::string function_return;
};

struct DecisionContext {
    std::string user_goal;
    std::string current_target;
    std::vector<HistoryEntry> history;
    std::string user_feedback;
};

}
```

---

### 1.2 LLM服务 (llm_service.hpp)

```cpp
namespace ai_decision {

class LLMService {
public:
    LLMService() {
        backends_["openai"] = std::make_unique<OpenAIBackend>();
        backends_["qwen"] = std::make_unique<QwenBackend>();
        current_backend_ = config_->backend;
    }
    
    Action decide(const DecisionContext& context) {
        std::string prompt = build_prompt(context);
        ModelBackend* backend = backends_[current_backend_].get();
        std::string response = backend->generate(prompt, config_->api_key);
        std::string json_str = JsonParser::extract_json_from_response(response);
        return JsonParser::parse_action(json_str);
    }

private:
    std::shared_ptr<Config> config_;
    std::shared_ptr<PromptManager> prompt_manager_;
    std::map<std::string, std::unique_ptr<ModelBackend>> backends_;
    std::string current_backend_;
    
    std::string build_prompt(const DecisionContext& context) {
        std::string prompt = prompt_manager_->get_control_prompt();
        replace_all(prompt, "{USER_TASK}", context.user_goal);
        replace_all(prompt, "{PREVIOUS_ACTIONS}", format_history(context.history));
        replace_all(prompt, "{MEMORY}", context.user_feedback);
        return prompt;
    }
};

}
```

---

### 1.3 视觉处理器 (vision_processor.hpp)

```cpp
namespace ai_decision {

class VisionProcessor {
public:
    VisionProcessor() : grounding_sam_url_("http://localhost:8001") {}
    
    ScanResult scan(const cv::Mat& image, 
                    const std::string& text_prompt = "table . chair . door . desk",
                    const cv::Mat& depth_image = cv::Mat()) {
        ScanResult result;
        result.scan_id = "scan_" + std::to_string(std::time(nullptr));
        
        std::string base64 = encode_image_base64(image);
        
        nlohmann::json request_body;
        request_body["image"] = base64;
        request_body["text_prompt"] = text_prompt;
        request_body["box_threshold"] = 0.3;
        request_body["text_threshold"] = 0.25;
        request_body["estimate_3d"] = true;
        
        if (!depth_image.empty()) {
            request_body["depth_image"] = encode_depth_raw_base64(depth_image);
            request_body["depth_width"] = depth_image.cols;
            request_body["depth_height"] = depth_image.rows;
        }
        
        std::string response = http_post(
            grounding_sam_url_ + "/detect", 
            request_body.dump(), 
            "application/json");
        
        nlohmann::json response_json = nlohmann::json::parse(response);
        
        if (response_json.value("success", false)) {
            for (const auto& det : response_json["detections"]) {
                DetectedObject obj;
                obj.id = det.value("label", "unknown") + "_" + std::to_string(result.objects.size());
                obj.type = det.value("label", "");
                obj.confidence = det.value("confidence", 0.0f);
                obj.distance = det.value("depth_distance_m", -1.0f);
                obj.angle = det.value("angle_deg", 0.0f);
                result.objects.push_back(obj);
            }
        }
        
        return result;
    }
    
    static float get_depth_at_center(const cv::Mat& depth_image, 
                                     int center_x, int center_y, 
                                     int box_width, int box_height) {
        if (depth_image.empty()) return -1.0f;
        
        int x1 = std::max(0, center_x - box_width / 4);
        int x2 = std::min(depth_image.cols - 1, center_x + box_width / 4);
        int y1 = std::max(0, center_y - box_height / 4);
        int y2 = std::min(depth_image.rows - 1, center_y + box_height / 4);
        
        std::vector<float> depths;
        
        if (depth_image.type() == CV_16U) {
            for (int y = y1; y <= y2; y += 2) {
                for (int x = x1; x <= x2; x += 2) {
                    uint16_t depth_mm = depth_image.at<uint16_t>(y, x);
                    if (depth_mm > 100 && depth_mm < 20000) {
                        depths.push_back(depth_mm / 1000.0f);
                    }
                }
            }
        }
        
        if (depths.empty()) return -1.0f;
        std::sort(depths.begin(), depths.end());
        return depths[depths.size() / 2];
    }

private:
    std::string grounding_sam_url_;
    std::string http_post(const std::string& url, const std::string& body, const std::string& content_type);
};

}
```

---

## 二、决策节点实现 (decision_node.cpp)

### 2.1 核心类定义

```cpp
namespace ai_decision_ros {

struct SemanticObject {
    std::string id, type;
    float world_x{0.0f}, world_y{0.0f}, world_yaw{0.0f};
    float confidence{0.0f};
    int detection_count{1};
    bool verified{false}, masked{false};
};

struct VisualFrontier {
    int id;
    float center_x, center_y, direction_deg;
    std::string description;
    std::string nearby_object_type;
    float nearby_object_distance;
};

class CoverageLayer {
public:
    void initialize_from_map(const nav_msgs::msg::OccupancyGrid& map) {
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        resolution_ = map.info.resolution;
        width_ = map.info.width;
        height_ = map.info.height;
        origin_x_ = map.info.origin.position.x;
        origin_y_ = map.info.origin.position.y;
        coverage_data_.assign(width_ * height_, -1);
        slam_map_ = map.data;
        initialized_ = true;
    }
    
    void update_from_scan(float robot_x, float robot_y, float robot_yaw_deg) {
        if (!initialized_) return;
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        float robot_yaw_rad = robot_yaw_deg * M_PI / 180.0f;
        float half_fov_rad = (COVERAGE_CAMERA_FOV / 2.0f) * M_PI / 180.0f;
        int ray_count = static_cast<int>(COVERAGE_CAMERA_FOV);
        
        for (int i = 0; i < ray_count; ++i) {
            float angle_offset = -half_fov_rad + (i * COVERAGE_CAMERA_FOV / ray_count * M_PI / 180.0f);
            float ray_angle = robot_yaw_rad + angle_offset;
            cast_ray(robot_x, robot_y, ray_angle);
        }
    }
    
    std::vector<VisualFrontier> detect_frontiers(
        const std::map<std::string, SemanticObject>& semantic_objects) {
        std::vector<VisualFrontier> frontiers;
        if (!initialized_) return frontiers;
        
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        std::vector<std::vector<std::pair<int, int>>> frontier_clusters;
        std::vector<bool> visited(width_ * height_, false);
        
        for (int y = 1; y < height_ - 1; ++y) {
            for (int x = 1; x < width_ - 1; ++x) {
                int idx = y * width_ + x;
                if (visited[idx]) continue;
                if (is_frontier_cell(x, y)) {
                    std::vector<std::pair<int, int>> cluster;
                    flood_fill_frontier(x, y, visited, cluster);
                    if (cluster.size() >= 5) {
                        frontier_clusters.push_back(cluster);
                    }
                }
            }
        }
        
        for (size_t i = 0; i < frontier_clusters.size(); ++i) {
            VisualFrontier frontier;
            frontier.id = static_cast<int>(i);
            float sum_x = 0, sum_y = 0;
            for (const auto& cell : frontier_clusters[i]) {
                sum_x += cell.first;
                sum_y += cell.second;
            }
            frontier.center_x = cell_to_world_x(sum_x / frontier_clusters[i].size());
            frontier.center_y = cell_to_world_y(sum_y / frontier_clusters[i].size());
            frontiers.push_back(frontier);
        }
        
        return frontiers;
    }
    
    float get_coverage_percentage() {
        if (!initialized_) return 0.0f;
        std::lock_guard<std::mutex> lock(coverage_mutex_);
        int total_known = 0, covered = 0;
        for (size_t i = 0; i < slam_map_.size(); ++i) {
            if (slam_map_[i] >= 0 && slam_map_[i] < 50) {
                total_known++;
                if (coverage_data_[i] >= 0) covered++;
            }
        }
        return total_known > 0 ? static_cast<float>(covered) / total_known : 0.0f;
    }

private:
    bool initialized_{false};
    float resolution_;
    int width_, height_;
    float origin_x_, origin_y_;
    std::vector<int8_t> slam_map_, coverage_data_;
    std::mutex coverage_mutex_;
    
    void cast_ray(float start_x, float start_y, float angle_rad);
    bool is_frontier_cell(int x, int y);
    void flood_fill_frontier(int x, int y, std::vector<bool>& visited, 
                             std::vector<std::pair<int, int>>& cluster);
};

class SemanticMemory {
public:
    void add_object(const DetectedObject& obj, float robot_x, float robot_y, float robot_yaw) {
        float obj_world_angle = obj.angle + robot_yaw;
        float angle_rad = obj_world_angle * M_PI / 180.0f;
        float world_x = robot_x + obj.distance * std::cos(angle_rad);
        float world_y = robot_y + obj.distance * std::sin(angle_rad);
        
        for (auto& [id, existing] : objects_) {
            float dist = std::sqrt(std::pow(existing.world_x - world_x, 2) + 
                                   std::pow(existing.world_y - world_y, 2));
            if (dist < 1.0f && existing.type.find(obj.type) != std::string::npos) {
                float total_weight = existing.detection_count + 1;
                existing.world_x = (existing.world_x * existing.detection_count + world_x) / total_weight;
                existing.world_y = (existing.world_y * existing.detection_count + world_y) / total_weight;
                existing.confidence = std::max(existing.confidence, obj.confidence);
                existing.detection_count++;
                return;
            }
        }
        
        SemanticObject sem_obj;
        sem_obj.id = "obj_" + std::to_string(objects_.size());
        sem_obj.type = obj.type;
        sem_obj.world_x = world_x;
        sem_obj.world_y = world_y;
        sem_obj.world_yaw = obj_world_angle;
        sem_obj.confidence = obj.confidence;
        objects_[sem_obj.id] = sem_obj;
    }
    
    SemanticObject* find_object(const std::string& type) {
        SemanticObject* best = nullptr;
        for (auto& [id, obj] : objects_) {
            if (obj.type.find(type) != std::string::npos && !obj.masked) {
                if (!best || obj.confidence > best->confidence) {
                    best = &obj;
                }
            }
        }
        return best;
    }
    
    void mask_object(const std::string& id) {
        if (objects_.count(id)) objects_[id].masked = true;
    }
    
    std::string format_memory() {
        if (objects_.empty()) return "No objects in semantic map.";
        std::ostringstream oss;
        oss << "Semantic Map (" << objects_.size() << " objects):\n";
        for (const auto& [id, obj] : objects_) {
            if (!obj.masked) {
                oss << "  - " << obj.type << " at (" << obj.world_x << ", " << obj.world_y 
                    << ") conf=" << obj.confidence << "\n";
            }
        }
        return oss.str();
    }

private:
    std::map<std::string, SemanticObject> objects_;
};

}
```

### 2.2 决策节点核心方法

```cpp
class AIDecisionNode : public rclcpp::Node {
public:
    AIDecisionNode(const rclcpp::NodeOptions& options) : Node("ai_decision_node", options) {
        llm_service_ = std::make_shared<ai_decision::LLMService>();
        vision_processor_ = std::make_shared<ai_decision::VisionProcessor>();
        memory_ = std::make_unique<SemanticMemory>();
        coverage_layer_ = std::make_unique<CoverageLayer>();
        
        image_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/color/image_raw", rclcpp::SensorDataQoS(),
            [this](const auto msg) { image_callback(msg); });
        
        depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/depth/image_rect_raw", rclcpp::SensorDataQoS(),
            [this](const auto msg) { depth_callback(msg); });
        
        instruction_sub_ = create_subscription<std_msgs::msg::String>(
            "/ai_decision/instruction", 10,
            [this](const auto msg) { instruction_callback(msg); });
        
        relative_goal_pub_ = create_publisher<geometry_msgs::msg::Point>("/relative_goal", 10);
        nav_target_pub_ = create_publisher<geometry_msgs::msg::PoseStamped>("/ai_decision/nav_target", 10);
        
        decision_thread_ = std::thread(&AIDecisionNode::decision_worker, this);
    }

private:
    void decision_worker() {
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
    
    void execute_interactive_loop(const std::string& instruction) {
        DecisionContext context;
        context.user_goal = instruction;
        bool task_completed = false;
        int iterations = 0;
        const int max_iterations = 20;
        
        while (running_ && !task_completed && iterations < max_iterations) {
            iterations++;
            if (is_cancelled_) break;
            
            context.user_feedback = memory_->format_memory();
            context.user_feedback += "\nCoverage: " + 
                std::to_string(static_cast<int>(coverage_layer_->get_coverage_percentage() * 100)) + "%";
            
            Action action = llm_service_->decide(context);
            
            if (action.type == ActionType::TaskComplete) {
                task_completed = true;
            } else {
                ActionResult result = execute_action(action);
                context.add_history(action, result);
            }
        }
    }
    
    ActionResult execute_action(const Action& action) {
        switch (action.type) {
            case ActionType::Goto: return execute_goto(action);
            case ActionType::Search: return execute_search(action);
            case ActionType::Explore: return execute_explore(action);
            case ActionType::Dialog: return execute_dialog(action);
            case ActionType::Grasp: return execute_grasp(action);
            case ActionType::Release: return execute_release(action);
            default: return {false, "Unknown action", "Unknown action type"};
        }
    }
    
    ActionResult execute_goto(const Action& action) {
        ActionResult result;
        if (auto* p = std::get_if<GotoParams>(&action.params)) {
            if (p->target_type == GotoParams::TargetType::Object) {
                SemanticObject* obj = memory_->find_object(p->target_object);
                if (obj) {
                    float target_yaw_rad = obj->world_yaw * M_PI / 180.0f;
                    geometry_msgs::msg::PoseStamped nav_target;
                    nav_target.header.frame_id = "map";
                    nav_target.pose.position.x = obj->world_x;
                    nav_target.pose.position.y = obj->world_y;
                    nav_target.pose.orientation.z = std::sin(target_yaw_rad / 2.0);
                    nav_target.pose.orientation.w = std::cos(target_yaw_rad / 2.0);
                    nav_target_pub_->publish(nav_target);
                    wait_for_nav_result();
                    result.success = last_nav_success_;
                    result.function_return = "Arrived at " + p->target_object;
                }
            } else if (p->target_type == GotoParams::TargetType::RelativeCoord) {
                geometry_msgs::msg::Point msg;
                msg.x = p->relative_distance;
                msg.z = p->relative_angle;
                relative_goal_pub_->publish(msg);
                wait_for_nav_result();
                result.success = last_nav_success_;
            }
        }
        return result;
    }
    
    ActionResult execute_search(const Action& action) {
        ActionResult result;
        if (auto* p = std::get_if<SearchParams>(&action.params)) {
            const int scan_steps = 4;
            const float angle_step = 90.0f;
            
            for (int step = 0; step < scan_steps; ++step) {
                if (step > 0) {
                    geometry_msgs::msg::Point turn_msg;
                    turn_msg.z = angle_step;
                    relative_goal_pub_->publish(turn_msg);
                    wait_for_nav_result();
                }
                
                cv::Mat image, depth;
                {
                    std::lock_guard<std::mutex> lock(image_mutex_);
                    image = latest_image_.clone();
                    depth = latest_depth_.clone();
                }
                
                std::string prompt = p->target_object.empty() ? 
                    "table . chair . door . desk" : p->target_object;
                
                ScanResult scan = vision_processor_->scan(image, prompt, depth);
                
                for (const auto& obj : scan.objects) {
                    if (obj.confidence >= 0.5f) {
                        memory_->add_object(obj, robot_x_, robot_y_, robot_yaw_);
                    }
                }
                
                coverage_layer_->update_from_scan(robot_x_, robot_y_, robot_yaw_);
            }
            
            SemanticObject* found = memory_->find_object(p->target_object);
            if (found) {
                result.success = true;
                result.function_return = "Found " + found->type + " at (" + 
                    std::to_string(found->world_x) + ", " + std::to_string(found->world_y) + ")";
            }
        }
        return result;
    }
    
    ActionResult execute_explore(const Action& action) {
        ActionResult result;
        if (auto* p = std::get_if<ExploreParams>(&action.params)) {
            float coverage = coverage_layer_->get_coverage_percentage();
            if (coverage >= 0.95f) {
                result.success = false;
                result.function_return = "区域已完全探索";
                return result;
            }
            
            current_frontiers_ = coverage_layer_->detect_frontiers(memory_->get_all_objects());
            
            if (current_frontiers_.empty()) {
                result.success = false;
                result.function_return = "没有发现可探索区域";
                return result;
            }
            
            int target_id = p->selected_frontier_id;
            if (target_id >= 0 && target_id < static_cast<int>(current_frontiers_.size())) {
                const VisualFrontier& target = current_frontiers_[target_id];
                geometry_msgs::msg::PoseStamped nav_target;
                nav_target.header.frame_id = "map";
                nav_target.pose.position.x = target.center_x;
                nav_target.pose.position.y = target.center_y;
                nav_target_pub_->publish(nav_target);
                wait_for_nav_result();
                
                if (last_nav_success_) {
                    ActionResult scan_result = execute_search(action);
                    result = scan_result;
                }
            }
        }
        return result;
    }
};
```

---

## 三、导航目标转换节点 (relative_goal_node.cpp)

```cpp
class RelativeGoalNode : public rclcpp::Node {
public:
    RelativeGoalNode() : Node("relative_goal_sender") {
        action_client_ = rclcpp_action::create_client<NavigateToPose>(this, "navigate_to_pose");
        
        subscription_ = create_subscription<geometry_msgs::msg::Point>(
            "relative_goal", 10,
            std::bind(&RelativeGoalNode::goal_callback, this, _1));
        
        nav_target_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
            "/ai_decision/nav_target", 10,
            std::bind(&RelativeGoalNode::nav_target_callback, this, _1));
        
        nav_result_pub_ = create_publisher<ai_decision_msgs::msg::NavResult>(
            "/ai_decision/nav_result", 10);
        
        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    }

private:
    void goal_callback(const geometry_msgs::msg::Point::SharedPtr msg) {
        auto current_pose = get_current_pose_from_tf();
        if (!current_pose) return;
        
        auto relative_pose = std::make_shared<geometry_msgs::msg::PoseStamped>();
        relative_pose->header.frame_id = "base_link";
        relative_pose->pose.position.x = msg->x;
        relative_pose->pose.position.y = msg->y;
        
        double relative_yaw = msg->z * M_PI / 180.0;
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, relative_yaw);
        relative_pose->pose.orientation = tf2::toMsg(q);
        
        auto goal_pose = transform_pose_to_map(relative_pose);
        send_navigation_goal(goal_pose, msg, current_pose);
    }
    
    void nav_target_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        auto current_pose = get_current_pose_from_tf();
        if (!current_pose) return;
        
        std::shared_ptr<geometry_msgs::msg::PoseStamped> goal_pose;
        
        if (msg->header.frame_id == "map") {
            goal_pose = msg;
        } else {
            goal_pose = transform_pose_to_map(msg);
        }
        
        send_navigation_goal_v2(goal_pose, current_pose);
    }
    
    std::shared_ptr<geometry_msgs::msg::PoseStamped> transform_pose_to_map(
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& pose_stamped) {
        auto transform = tf_buffer_->lookupTransform(
            "map", pose_stamped->header.frame_id, 
            this->now(), std::chrono::seconds(1));
        
        auto transformed_pose = std::make_shared<geometry_msgs::msg::PoseStamped>();
        transformed_pose->header.frame_id = "map";
        
        double t_x = transform.transform.translation.x;
        double t_y = transform.transform.translation.y;
        
        tf2::Quaternion q_transform;
        tf2::fromMsg(transform.transform.rotation, q_transform);
        double yaw_transform = tf2::getYaw(q_transform);
        
        double x = pose_stamped->pose.position.x;
        double y = pose_stamped->pose.position.y;
        
        tf2::Quaternion q_pose;
        tf2::fromMsg(pose_stamped->pose.orientation, q_pose);
        double yaw_pose = tf2::getYaw(q_pose);
        
        transformed_pose->pose.position.x = t_x + x * std::cos(yaw_transform) - y * std::sin(yaw_transform);
        transformed_pose->pose.position.y = t_y + x * std::sin(yaw_transform) + y * std::cos(yaw_transform);
        
        double transformed_yaw = yaw_transform + yaw_pose;
        tf2::Quaternion q_transformed;
        q_transformed.setRPY(0.0, 0.0, transformed_yaw);
        transformed_pose->pose.orientation = tf2::toMsg(q_transformed);
        
        return transformed_pose;
    }
    
    void send_navigation_goal_v2(
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& goal_pose,
        const std::shared_ptr<geometry_msgs::msg::PoseStamped>& current_pose) {
        
        auto goal_msg = NavigateToPose::Goal();
        goal_msg.pose = *goal_pose;
        
        auto send_goal_options = rclcpp_action::Client<NavigateToPose>::SendGoalOptions();
        
        send_goal_options.result_callback = 
            [this, goal_pose](const GoalHandleNavigateToPose::WrappedResult& result) {
                ai_decision_msgs::msg::NavResult nav_msg;
                switch (result.code) {
                    case rclcpp_action::ResultCode::SUCCEEDED:
                        nav_msg.status = "completed";
                        nav_msg.message = "Navigation completed successfully";
                        nav_msg.final_pose_x = goal_pose->pose.position.x;
                        nav_msg.final_pose_y = goal_pose->pose.position.y;
                        break;
                    case rclcpp_action::ResultCode::ABORTED:
                        nav_msg.status = "error";
                        nav_msg.message = "Navigation aborted";
                        break;
                    case rclcpp_action::ResultCode::CANCELED:
                        nav_msg.status = "cancelled";
                        nav_msg.message = "Navigation cancelled";
                        break;
                    default:
                        nav_msg.status = "error";
                        nav_msg.message = "Unknown status";
                        break;
                }
                nav_result_pub_->publish(nav_msg);
            };
        
        action_client_->async_send_goal(goal_msg, send_goal_options);
    }
};
```

---

## 四、Web服务器 (web_server.py)

```python
class ROSBridgeNode(Node):
    def __init__(self, connection_manager: ConnectionManager):
        super().__init__('ai_decision_web_bridge')
        self.connection_manager = connection_manager
        
        self.image_sub = self.create_subscription(
            Image, '/camera/color/image_raw', self.image_callback, qos_profile)
        
        self.instruction_pub = self.create_publisher(
            String, '/ai_decision/instruction', 10)
        
        self.user_response_pub = self.create_publisher(
            String, '/ai_decision/user_response', 10)
        
        self.task_status_sub = self.create_subscription(
            TaskStatus, '/ai_decision/task_status', self.task_status_callback, 10)
        
        self.semantic_map_sub = self.create_subscription(
            SemanticMap, '/ai_decision/semantic_map', self.semantic_map_callback, 10)
        
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.robot_pose_timer = self.create_timer(0.2, self.robot_pose_timer_callback)

    def task_status_callback(self, msg):
        status_data = {
            'task_id': msg.task_id,
            'goal': msg.goal,
            'status': msg.status,
            'current_action': msg.current_action,
            'progress_percentage': msg.progress_percentage,
            'robot_pose': {'x': msg.robot_pose_x, 'y': msg.robot_pose_y, 'z': msg.robot_pose_z},
            'llm_thought': msg.error_message
        }
        self.connection_manager.broadcast_sync({
            'type': 'task_status',
            'data': status_data,
            'timestamp': datetime.now().isoformat()
        })

    def semantic_map_callback(self, msg):
        objects_list = []
        for obj in msg.objects:
            objects_list.append({
                'id': obj.id,
                'type': obj.type,
                'position': {'x': obj.position_x, 'y': obj.position_y},
                'confidence': obj.confidence
            })
        self.connection_manager.broadcast_sync({
            'type': 'semantic_map',
            'data': {'objects': objects_list, 'total_objects': msg.total_objects}
        })

    def robot_pose_timer_callback(self):
        try:
            transform = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            x = transform.transform.translation.x
            y = transform.transform.translation.y
            q = transform.transform.rotation
            yaw_rad = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 
                                 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.connection_manager.broadcast_sync({
                'type': 'robot_pose',
                'data': {'x': x, 'y': y, 'z': math.degrees(yaw_rad)}
            })
        except:
            pass

    def send_instruction(self, instruction):
        msg = String()
        msg.data = json.dumps({"instruction": instruction})
        self.instruction_pub.publish(msg)


app = FastAPI()

@app.post("/v1/control")
async def control_api(req: Request):
    data = await req.json()
    instruction = data.get("instruction", "")
    if ros_node:
        ros_node.send_instruction(instruction)
    return {"status": "instruction_sent", "instruction": instruction}

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await connection_manager.connect(websocket)
    try:
        while True:
            data = await asyncio.wait_for(websocket.receive_text(), timeout=2.0)
            message = json.loads(data)
            if message.get("type") == "ping":
                await websocket.send_json({
                    "type": "pong",
                    "robot_online": ros_node.check_robot_online()
                })
    except WebSocketDisconnect:
        connection_manager.disconnect(websocket)
```

---

## 五、Launch启动文件

### 5.1 AI系统启动

```python
def generate_launch_description():
    ai_decision_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ai_decision_ros_dir, 'launch', 'ai_decision.launch.py')),
        launch_arguments={
            'api_key': api_key,
            'backend': backend,
            'camera_topic': camera_topic,
        }.items())
    
    web_server_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ai_decision_web_dir, 'launch', 'web_server.launch.py')))
    
    relative_goal_node = Node(
        package='my_nav2_slam_sim',
        executable='relative_goal_node',
        name='relative_goal_node',
        output='screen')
    
    return LaunchDescription([
        ai_decision_launch,
        web_server_launch,
        relative_goal_node
    ])
```

### 5.2 相机启动

```python
def launch_setup(context, *args, **kwargs):
    t265_params = {
        'camera_name': 't265',
        'device_type': 't265',
        'serial_no': '952322110256',
        'enable_pose': True,
        'pose_fps': 200,
        'publish_odom_tf': True,
        'odom_frame_id': 'odom_frame',
    }
    
    d435_params = {
        'camera_name': 'camera',
        'device_type': 'd435',
        'serial_no': '136522070687',
        'enable_depth': True,
        'enable_color': True,
        'depth_module.profile': '640,480,30',
        'rgb_camera.profile': '640,480,30',
    }
    
    t265_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        namespace='t265',
        parameters=[t265_params])
    
    d435_node = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        namespace='camera',
        parameters=[d435_params])
    
    return [t265_node, d435_node]
```

### 5.3 SLAM导航启动

```python
def launch_setup(context, *args, **kwargs):
    nav2_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(launch_dir, 'navigation_launch.py')),
        launch_arguments={
            'namespace': namespace,
            'params_file': params_file,
        }.items())
    
    rtabmap_slam_params = [{
        'frame_id': 'camera_link',
        'subscribe_depth': True,
        'subscribe_odom': True,
        'odom_topic': '/t265/pose/sample',
        'map_frame_id': 'map',
        'base_frame_id': 'base_link',
        'publish_tf': True,
        'Grid/RayTracing': 'true',
        'Grid/3D': 'false',
        'Grid/RangeMax': '8.0',
    }]
    
    rtabmap_slam_cmd = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        parameters=rtabmap_slam_params,
        remappings=[
            ('rgb/image', '/camera/color/image_raw'),
            ('depth/image', '/camera/depth/image_rect_raw'),
            ('odom', '/t265/pose/sample'),
        ])
    
    return [rtabmap_slam_cmd, nav2_cmd]
```

---

## 六、自定义消息

```
# TaskStatus.msg
string task_id
string goal
string status
string current_action
float32 progress_percentage
float32 robot_pose_x
float32 robot_pose_y
float32 robot_pose_z
string error_message

# SemanticMap.msg
SemanticObject[] objects
int32 total_objects
float32 robot_pose_x
float32 robot_pose_y
float32 robot_pose_z

# NavResult.msg
string status
string message
string error_code
float32 final_pose_x
float32 final_pose_y
float32 final_pose_z
```

---

## 七、LLM提示词

```
SYSTEM:
You are a robotic brain. Achieve the "User Goal" by coordinating actions.

OUTPUT FORMAT (JSON only):
{
  "thought": "Chain of Thought...",
  "action": "goto|search|explore|grasp|release|dialog|task_complete",
  "params": {...}
}

AVAILABLE ACTIONS:

1. search - 360-degree scan
   {"action": "search", "params": {"target": "blue chair", "scan_360": true}}

2. goto - Navigation
   - Relative: {"action": "goto", "params": {"distance": 1.0, "angle": 0}}
   - Object: {"action": "goto", "params": {"target": "red chair"}}
   - Absolute: {"action": "goto", "params": {"x": 3.5, "y": 2.0}}

3. explore - Autonomous exploration
   {"action": "explore", "params": {"target": "blue chair", "frontier_id": 0}}

4. grasp - Grasp object
   {"action": "grasp", "params": {"target": "red block"}}

5. release - Release object
   {"action": "release", "params": {"location": "table"}}

6. dialog - Communicate
   {"action": "dialog", "params": {"content": "Which chair?"}}

7. task_complete - End task
   {"action": "task_complete", "params": {"content": "Done!"}}

CONTEXT:
User Goal: {USER_TASK}
Previous Actions: {PREVIOUS_ACTIONS}
Memory: {MEMORY}
```

---

## 八、Nav2配置 (nav2_rtabmap_params_robot.yaml)

```yaml
controller_server:
  ros__parameters:
    controller_frequency: 10.0
    controller_plugins: ["FollowPath"]
    FollowPath:
      plugin: "dwb_core::DWBLocalPlanner"
      max_vel_x: 0.3
      max_vel_theta: 1.0
      xy_goal_tolerance: 0.25

local_costmap:
  local_costmap:
    ros__parameters:
      global_frame: odom_frame
      robot_base_frame: base_footprint
      rolling_window: true
      width: 3
      height: 3
      resolution: 0.05
      plugins: ["obstacle_layer", "inflation_layer"]

global_costmap:
  global_costmap:
    ros__parameters:
      global_frame: map
      robot_base_frame: base_footprint
      resolution: 0.05
      plugins: ["static_layer", "inflation_layer"]

planner_server:
  ros__parameters:
    planner_plugins: ["GridBased"]
    GridBased:
      plugin: "nav2_navfn_planner/NavfnPlanner"
      tolerance: 0.5
      use_astar: true
```
